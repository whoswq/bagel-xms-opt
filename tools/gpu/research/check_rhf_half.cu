// SPDX-License-Identifier: GPL-3.0-or-later
// Compare the fused device transform to GEMMul8 plus the original transpose.
#include <src/util/cuda/runtime.cuh>
#include <gemmul8.hpp>
#include <src/gpu/packed_encode.cuh>
#include <src/gpu/rhf_half.cuh>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace bagel::gpu {
static thread_local Traffic& traffic=device_traffic();
__host__ __device__ inline size_t triangle(int i) { return size_t(i)*(i+1)/2; }
#include <src/gpu/ozaki2.cuh>
}
using namespace bagel::gpu;
namespace h12 = bagel::gpu::oz2::rhf_half;

// Force the one-column failure of the CRT workspace query. Check both
// sum cancellation and the low bits lost when rounding a product.
void check_whitening_fallback(cublasHandle_t h) {
  constexpr int q = 131, cols = 3;
  std::vector<double> m(q*q), b(q*cols), out(b.size());
  for (int i=0; i<q; ++i) {
    m[i] = 0x1p54;
    m[i+q] = 1.;
    m[i+2*q] = -0x1p54;
    m[i+3*q] = 1. + 0x1p-27;
    m[i+4*q] = -1.;
  }
  b[0] = b[1] = b[2] = 1.;
  b[q+3] = 1. - 0x1p-27;
  b[q+4] = 1.;
  Buffer<> a, x, y(b.size());
  a.upload(m);
  x.upload(b);
  oz2::Ops ops;
  ops.limit = device_traffic().live;
  bool saved = false;
  ops.whiten(h, false, q, cols, a.p, x.p, y.p, &saved, true);
  y.download(out.data(), out.size());
  if (ops.work.count || saved) throw std::runtime_error("expected workspace-free whitening");
  for (int i=0; i<q; ++i)
    if (out[i]!=1. || out[i+q]!=-0x1p-54 || out[i+2*q]!=0.)
      throw std::runtime_error("compensated whitening mismatch");
}

template<class F>
float ms(F f) {
  cudaEvent_t a,b;
  check(cudaEventCreate(&a));
  check(cudaEventCreate(&b));
  std::vector<float> samples(5);
  for (int i=0;i<4;i++) f();
  for (float& dt:samples) {
    check(cudaEventRecord(a));
    for (int i=0;i<5;i++) f();
    check(cudaEventRecord(b));
    check(cudaEventSynchronize(b));
    check(cudaEventElapsedTime(&dt,a,b));
  }
  check(cudaEventDestroy(a));
  check(cudaEventDestroy(b));
  std::sort(samples.begin(),samples.end());
  return samples[2]/5;
}

__global__ void generate(double* input,size_t count) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<count) {
    unsigned x=i*2654435761u;
    x=(x^(x>>17))*1664525u+1013904223u;
    input[i]=ldexp(double(int(x))*0x1p-31,-int(x&63));
  }
}

template<int N, int Strip>
size_t test(cublasHandle_t h,int n,int rows,int occ,bool timing=false) {
  if (!h12::supported<N,Strip>()) throw std::runtime_error("unsupported IMMA kernel");
  int stride=0;
  std::vector<int> map(n*n);
  for (int i=0;i<n;++i) for (int j=0;j<=i;++j)
    map[i*n+j]=map[j*n+i]=j==0 || (i*7+j*13)%11==0 ? 0 : ++stride;
  ++stride;
  const int m=n*rows;
  size_t count=size_t(m)*occ;
  Buffer<int> index;
  index.upload(map);
  Buffer<> tri(size_t(stride)*rows),coeff(n*occ),tmp(count),ref(count),got(count);
  Buffer<int16_t> shifts(m);
  generate<<<(tri.count+255)/256,256>>>(tri.p,tri.count);
  generate<<<(coeff.count+255)/256,256>>>(coeff.p,coeff.count);
  check(cudaMemset2D(tri.p,stride*8,0,8,rows));
  const double one=1.,zero=0.;
  auto product=[&](void* work,void* encoded) {
    return gemmul8::gemm<double>(h,CUBLAS_OP_T,CUBLAS_OP_N,m,occ,n,&one,tri.p,n,coeff.p,n,
                                &zero,tmp.p,m,12,true,work,encoded,nullptr,true,false,true,false);
  };
  const auto sizes=product(nullptr,nullptr);
  int ld=oz2::encoding_stride(n,m,12,size_t(sizes.at(1)));
  if (!ld) throw std::runtime_error("unsupported layout");
  Buffer<unsigned char> code(size_t(sizes.at(1))), work(size_t(sizes.at(0))), rhs(h12::rhs_bytes(n,N));
  oz2::encode(tri.p,stride,index.p,n,m,ld,12,code.p,shifts.p,false);
  auto reference=[&] {
    product(work.p,code.p);
    oz2::transpose_blocks<<<dim3((n+31)/32,(rows+31)/32,occ),dim3(32,8)>>>(tmp.p,ref.p,n,rows,rows);
  };
  reference();
  h12::prepare(n,occ,N,coeff.p,work.p,rhs.p);
  auto fused=[&] {
    h12::direct<N,Strip>(n,rows,occ,tri.p,stride,index.p,shifts.p,rhs.p,got.p);
  };
  check(cudaMemset(got.p,0xff,count*8));
  fused();
  check(cudaGetLastError());
  std::vector<double> x(count),y(count);
  ref.download(x.data(),count);
  got.download(y.data(),count);
  for (size_t j=0;j<count;++j) {
    if (!std::isfinite(y[j]) || x[j]!=y[j]) {
      std::fprintf(stderr,"n=%d rows=%d occ=%d element=%zu expected=%a actual=%a\n",n,rows,occ,j,x[j],y[j]);
      throw std::runtime_error("half transform mismatch");
    }
  }
  if (timing) {
    float cached=ms(reference),direct=ms(fused);
    std::printf("n=%d rows=%d cols=%d strip=%d cached_ms=%.4f direct_ms=%.4f\n",n,rows,occ,Strip,cached,direct);
  }
  return count;
}

int main() try {
  Blas h;
  check(cublasCreate(&h.h));
  check_whitening_fallback(h.h);
  size_t count=0;
  for (int n:{47,256,511,778,1024,1025}) {
    count+=test<96,4>(h.h,n,7,88);
    count+=test<64,2>(h.h,n,3,61);
    count+=test<32,4>(h.h,n,1,25);
  }
  count+=test<96,2>(h.h,778,160,88,true);
  count+=test<96,4>(h.h,778,160,88,true);
  std::printf("elements=%zu failed=0 abs_fallback=0\n",count);
} catch (const std::exception& e) {
  std::fprintf(stderr,"failed=1 %s\n",e.what());
  return 1;
}
