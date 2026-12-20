// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/multi/casscf/cuda/plan.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <gemmul8.hpp>
#include <src/gpu/packed_encode.cuh>
#include <src/multi/casscf/cuda/ozaki/epilogue.cuh>
#include <src/multi/casscf/cuda/ozaki/mma.cuh>
#include <src/multi/casscf/cuda/ozaki/reduce_fused.cuh>
#include <random>
#include <vector>
#include <cstdio>
#include <stdexcept>
#include <cmath>
#include <sstream>
namespace r=bagel::gpu::oz2::reduction;
static void check(cudaError_t err) {
  if (err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
struct Timer {
  cudaEvent_t t;
  Timer() { check(cudaEventCreate(&t)); }
  ~Timer() { cudaEventDestroy(t); }
  void record() { check(cudaEventRecord(t)); }
  float since(const Timer& start) const {
    float ms;
    check(cudaEventElapsedTime(&ms,start.t,t));
    return ms;
  }
};
template<typename T> struct Array {
  T* p;
  explicit Array(size_t n) { check(cudaMalloc(&p,n*sizeof(T))); }
  ~Array() { cudaFree(p); }
  void upload(const std::vector<T>& src) {
    check(cudaMemcpy(p,src.data(),src.size()*sizeof(T),cudaMemcpyHostToDevice));
  }
};
// Compare register accumulation against an independent host merge.
// Exercise signs, cancellation, the 2^30 bound and padded rows.
static void check_merge(int parts) {
  const int rows=61,ld=64,cols=9;
  const size_t count=ld*cols*r::mods;
  std::vector<int32_t> partial(parts*count),full(count);
  std::mt19937 gen(13+parts);
  int bound=(1<<30)/parts;
  std::uniform_int_distribution<int> random(-bound,bound);
  for (size_t i=0;i<count;++i) for (int j=0;j<parts;++j) {
    const int v=i%5==0 ? bound : i%5==1 ? -bound : i%5==2 ? (j%2 ? bound : -bound) : random(gen);
    partial[i+j*count]=v;
    full[i]+=v;
  }
  Array<int32_t> split(partial.size()),merged(count);
  Array<int16_t> shifts(ld);
  Array<double> ref(rows*cols),got(rows*cols);
  split.upload(partial);
  merged.upload(full);
  shifts.upload(std::vector<int16_t>(ld,-47));
  auto run=[&](auto op) {
    op<<<dim3(1,cols),128>>>(split.p,shifts.p,shifts.p,got.p,rows,cols,ld,-.25,0.,parts);
    check(cudaGetLastError());
    std::vector<double> x(rows*cols),y(rows*cols);
    check(cudaMemcpy(x.data(),ref.p,x.size()*sizeof(double),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(),got.p,y.size()*sizeof(double),cudaMemcpyDeviceToHost));
    if (x!=y) throw std::runtime_error("register merge mismatch");
  };
  r::restore<1><<<dim3(1,cols),128>>>(merged.p,shifts.p,shifts.p,ref.p,rows,cols,ld,-.25,0.);
  check(cudaGetLastError());
  run(r::restore<0>);
  if (parts==2) run(r::restore<2>);
  std::printf("merge parts=%d exact=1\n",parts);
}
void compare(cublasHandle_t h,int m,int n,int extra) {
  const int k=r::streamed::pitch,ld=k+extra;
  r::Layout l(m,n,k);
  const size_t cap=l.bytes_a+l.bytes_b+8*l.c*r::mods;
  if (!l.valid(cap,2) || l.valid(cap-1,2)) throw std::runtime_error("workspace limit");
  Array<unsigned char> work(cap),rhs(l.bytes_b);
  Array<double> x(m*ld),y(n*ld),ref(m*n),out(m*n);
  std::mt19937 gen(m+10*n);
  std::uniform_real_distribution<double> u(-1,1);
  auto fill=[&](Array<double>& dest,int rows) {
    std::vector<double> v(rows*ld,std::nan(""));
    for(int i=0;i<rows;++i) for(int j=0;j<k;++j)
      v[i*ld+j]=i==0 ? 0. : std::ldexp(u(gen),i%7-3-j%17);
    dest.upload(v);
  };
  fill(x,m); fill(y,n);
  const double a=-.25;
  if (!r::product(h,m,n,k,ld,a,x.p,y.p,0.,ref.p,work.p,nullptr,rhs.p,false,false,2,cap))
    throw std::runtime_error("baseline");
  for(int parts : {4,16}) {
    size_t need=bagel::gpu::oz2::gm::common::padding(2*l.ld)+
                size_t(r::mods)*(k*((n+31)/32*32)+4*parts*l.c);
    if (!r::streamed::Route::fits(l,n,parts,need) || r::streamed::Route::fits(l,n,parts,need-1) ||
        r::streamed::Route::fits(l,n,3,cap) || need>cap) throw std::runtime_error("streamed limit");
    for(int beta : {0,1}) {
      if (beta) {
        check(cudaMemcpy(out.p,ref.p,m*n*sizeof(double),cudaMemcpyDeviceToDevice));
        if (!r::product(h,m,n,k,ld,a,x.p,y.p,1.,ref.p,work.p,nullptr,rhs.p,false,true,2,cap))
          throw std::runtime_error("baseline accumulation");
      } else if(!r::product(h,m,n,k,ld,a,x.p,y.p,0.,ref.p,work.p,nullptr,rhs.p,false,true,2,cap))
        throw std::runtime_error("baseline overwrite");
      r::streamed::Route::run(l,m,n,ld,a,x.p,beta,out.p,work.p,reinterpret_cast<int8_t*>(rhs.p),parts);
      check(cudaGetLastError());
      std::vector<double> p(m*n),q(m*n);
      check(cudaMemcpy(p.data(),out.p,m*n*sizeof(double),cudaMemcpyDeviceToHost));
      check(cudaMemcpy(q.data(),ref.p,m*n*sizeof(double),cudaMemcpyDeviceToHost));
      for(size_t i=0;i<p.size();++i) if(!std::isfinite(p[i]) || p[i]!=q[i])
        throw std::runtime_error("streamed mismatch");
    }
  }
  using Route=r::streamed::Route;
  const size_t packed=Route::cache_bytes(n);
  Array<unsigned char> cache(packed);
  Array<double> scratch(m*n);
  std::ostringstream log;
  Route route;
  route.planned=true;
  route.parts=4;
  bool is_packed=false;
  auto run=[&](unsigned char* b,size_t bytes,bool ready) {
    return route.apply<Timer>(h,1,m,n,ld,a,x.p,y.p,0.,out.p,work.p,cap,b,ready,
                             scratch.p,m*n,log,bytes,&is_packed);
  };
  if (run(work.p,packed,false)) throw std::runtime_error("aliased RHS");
  // Alternate capacities, retain a cache across X changes, and replace
  // pair data while retaining the same addresses.
  for (size_t bytes : {l.bytes_b,packed,packed,l.bytes_b}) {
    fill(y,n);
    for (int reuse : {0,1}) {
      fill(x,m);
      if (!r::product(h,m,n,k,ld,a,x.p,y.p,0.,ref.p,work.p,nullptr,rhs.p,false,false,2,cap))
        throw std::runtime_error("changed RHS baseline");
      check(cudaMemset(work.p,0xff,cap));
      if (!run(cache.p,bytes,reuse) || is_packed!=(bytes>=packed))
        throw std::runtime_error("RHS route");
      std::vector<double> p(m*n),q(m*n);
      check(cudaMemcpy(p.data(),out.p,m*n*sizeof(double),cudaMemcpyDeviceToHost));
      check(cudaMemcpy(q.data(),ref.p,m*n*sizeof(double),cudaMemcpyDeviceToHost));
      for (size_t i=0;i<p.size();++i) if (!std::isfinite(p[i]) || p[i]!=q[i])
        throw std::runtime_error("packed RHS mismatch");
    }
  }
  std::printf("rows=%d cols=%d depth=%d exact=1\n",m,n,ld);
}
int main(){
  cublasHandle_t h;
  if (cublasCreate(&h)!=CUBLAS_STATUS_SUCCESS) return 1;
  if(!r::streamed::occupancy<96>()) return 77;
  for (int parts : {1,2,4,16,32}) check_merge(parts);
  compare(h,33,7,4);
  compare(h,64,47,2);
  compare(h,77,92,0);
  compare(h,31,96,32);
  cublasDestroy(h);
  std::puts("failed=0 abs_fallback=0");
}
