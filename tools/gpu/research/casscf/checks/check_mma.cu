// SPDX-License-Identifier: GPL-3.0-or-later
// Exercise SM80+ direct kernels independent of timing and cache decisions.
// Compare the complete padded output with the staged computation.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <gemmul8.hpp>
#include <src/gpu/packed_encode.cuh>
#include <src/multi/casscf/cuda/ozaki/source.cuh>
#include <src/multi/casscf/cuda/ozaki/mma.cuh>
#include <src/multi/casscf/cuda/ozaki/orbital.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace oz=bagel::gpu::oz2;
static void check(cudaError_t status) {
  if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
#ifdef BAGEL_CAS_ORBITAL_IMMA
// Exhaust the complete signed dot-product interval, including both
// endpoints and all ties of modulus 256. Use integer division as oracle.
constexpr int max_dot=1<<24;
__global__ void check_short(oz::imul::Divisors<18> div,int* mismatch) {
#if __CUDA_ARCH__ >= 800
  static_assert(oz::imul::short_pitch*128*128==max_dot);
  int v=int(blockIdx.x*blockDim.x+threadIdx.x)-max_dot;
  if (v>max_dot) return;
  auto d=oz::imul::rounded(div.table[blockIdx.y]);
  const int p=int(d.x);
  int expected=((v+p/2)%p+p)%p-p/2;
  if (oz::imul::centered_short(v,d)!=unsigned(expected)) atomicExch(mismatch,1);
#endif
}
template<class T> struct Array {
  T* p=nullptr;
  explicit Array(size_t count) { check(cudaMalloc(&p,count*sizeof(T))); }
  Array(const Array&)=delete;
  Array& operator=(const Array&)=delete;
  ~Array() { cudaFree(p); }
  void upload(const std::vector<T>& x) {
    check(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));
  }
};

// Exercise each direct tile even if the device would prefer another
// implementation. Compare with GEMMul8 using its own packed-A encoder.
template<int Count> static size_t orbital(cublasHandle_t h,int n,int cols) {
  constexpr int b=9,q=b+5;
  const int stride=n*(n+1)/2,rows=n*b;
  std::mt19937 rng(813+n+cols);
  std::vector<double> tri(stride*b),trial(n*cols),x(rows*cols),y(n*cols*q);
  std::vector<int> map(n*n);
  for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
    const int m=std::max(i,j);
    map[i*n+j]=m*(m+1)/2+std::min(i,j);
  }
  for (auto& v:tri) v=std::ldexp(std::uniform_real_distribution<double>(-1.,1.)(rng),-int(rng()%64));
  std::fill_n(tri.begin(),stride,0.);
  for (auto& v:trial) v=std::uniform_real_distribution<double>(-1.,1.)(rng);
  Array<double> in(tri.size()),rhs(trial.size()),ref(x.size()),out(y.size());
  Array<int> index(map.size());
  Array<int16_t> shifts(rows);
  index.upload(map);
  rhs.upload(trial);
  const double one=1.,zero=0.;
  auto library=[&](void* work,void* code) {
    return gemmul8::gemm<double>(h,CUBLAS_OP_T,CUBLAS_OP_N,rows,cols,n,&one,
        in.p,n,rhs.p,n,&zero,ref.p,rows,Count,true,work,code,nullptr,true,false,code!=nullptr,false);
  };
  const auto sizes=library(nullptr,nullptr);
  const auto bytes=size_t(sizes.at(0))+256;
  const int pitch=oz::encoding_stride(n,rows,Count,size_t(sizes.at(1)));
  if (!pitch) throw std::runtime_error("incompatible GEMMul8 panel");
  const auto select=oz::orbital::select<Count>;
  if (select(n,b,cols,0) || select(31,b,cols,bytes) || select(n,b,97,bytes))
    throw std::runtime_error("orbital guard failed");
  auto run=select(n,b,cols,bytes);
  if (!run) return 0;
  Array<unsigned char> stage(bytes),scratch(bytes);
  for (int pass=0;pass<2;++pass) {
    if (pass) for (auto& v:tri) v=-v;
    in.upload(tri);
    oz::encode(in.p,stride,index.p,n,rows,pitch,Count,stage.p,shifts.p,false);
    library(stage.p+((size_t(sizes.at(1))+255)&~size_t(255)),stage.p);
    check(cudaMemset(out.p,0,y.size()*sizeof(double)));
    // On the second pass keep the encoded RHS across a short final panel.
    const int step=pass ? 7 : b;
    for (int j=0;j<b;j+=step)
      run(n,q,std::min(step,b-j),cols,in.p+j*stride,shifts.p+j*n,stride,scratch.p,
          rhs.p,out.p+2+j,pass!=0);
    check(cudaGetLastError());
    check(cudaMemcpy(x.data(),ref.p,x.size()*sizeof(double),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(),out.p,y.size()*sizeof(double),cudaMemcpyDeviceToHost));
    for (int mu=0;mu<n;++mu) for (int i=0;i<cols;++i) for (int p=0;p<q;++p) {
      const double expected=p<2 || p>=b+2 ? 0. : x[mu+n*(p-2+b*i)];
      if (!std::isfinite(expected) || y[p+q*(i+cols*mu)]!=expected)
        throw std::runtime_error("orbital half transform mismatch");
    }
  }
  return 2*y.size();
}
#endif

int main() try {
#ifndef BAGEL_CAS_ORBITAL_IMMA
  return 77;
#else
  cublasHandle_t h{};
  if (cublasCreate(&h)!=CUBLAS_STATUS_SUCCESS) return 2;
  bool tested=true;
  for (int count:{14,18}) {
    size_t values=0;
    int skipped=0;
    for (int n:{32,127,230,257,1025}) for (int cols:{1,17,32,33,64,65,96}) {
      const auto size=count==14 ? orbital<14>(h,n,cols) : orbital<18>(h,n,cols);
      if (!size) ++skipped;
      values+=size;
    }
    if (!values) tested=false;
    std::printf("IMMA orbital mods=%d outputs_with_guards=%zu skipped=%d\n",count,values,skipped);
  }

  cublasDestroy(h);
  if (!tested) return 77;
  Array<int> flag(1);
  check(cudaMemset(flag.p,0,sizeof(int)));
  check_short<<<dim3(2*max_dot/256+1,18),256>>>(oz::imul::Divisors<18>{},flag.p);
  check(cudaGetLastError());
  int mismatch=0;
  check(cudaMemcpy(&mismatch,flag.p,sizeof(int),cudaMemcpyDeviceToHost));
  if (mismatch) throw std::runtime_error("short INT8 dot mismatch");
  std::printf("IMMA centered checks=%d failed=0\n",18*(2*max_dot+1));
  return 0;
#endif
} catch (const std::exception& e) {
  std::fprintf(stderr,"failed=1 %s\n",e.what());
  return 1;
}
