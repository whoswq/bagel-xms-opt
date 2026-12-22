// SPDX-License-Identifier: GPL-3.0-or-later
// Include at global scope. The optional fixed probe also needs ci_probe
// and ci/gram.cuh in bagel::gpu before this header.
#pragma once
#ifdef BAGEL_GEMMUL8
#include <src/util/cuda/runtime.cuh>
#include <gemmul8.hpp>
#include <array>
#include <initializer_list>

namespace bagel { namespace gpu {
namespace oz_ci {
__global__ void mirror_gram(int n,double* a) {
  const int i=threadIdx.x,j=blockIdx.x;
  a+=size_t(blockIdx.y)*n*n;
  if (i<j) a[i+n*j]=a[j+n*i];
}
} // namespace oz_ci

// Ordered self-Grams only. Each state starts a fresh sum; later K tiles
// read the previous lower triangle. Query every candidate before timing.
struct FullOzGram {
  Buffer<unsigned char> scratch;
  int k=0,n=0,tile=0;

  auto panel(cublasHandle_t blas,int r,int mods,const double* a,double* out,void* work) const {
    const double one=1.,zero=0.;
    return gemmul8::syrk<double>(blas,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,
        n,std::min(tile,k-r),&one,a+r,k,r ? &one : &zero,out,n,mods,true,work);
  }

  void setup(cublasHandle_t blas,int rows,int width,std::initializer_list<int> candidates,
             const double* a,double* out) {
    if (rows<1 || rows>226512 || width<1 || width>144 || !a || !out || !candidates.size())
      throw runtime_error("Unsupported CI Gram input");
    cudaStream_t stream{};
    cublasPointerMode_t mode;
    check(cublasGetStream(blas,&stream));
    check(cublasGetPointerMode(blas,&mode));
    if (stream || mode!=CUBLAS_POINTER_MODE_HOST) throw runtime_error("Expected default CI Gram handle");
    k=rows; n=width;
    size_t available,total;
    check(cudaMemGetInfo(&available,&total));
    const size_t budget=std::min(size_t(512)<<20,std::max(scratch.count,available/3));
    // Protect INT32 dot products. Cover first, repeated and tail tiles.
    for (tile=std::min(65536,k);tile;tile/=2) {
      size_t bytes=0;
      for (int mods:candidates) for (int r : {0,tile,k-k%tile}) {
        if (r>=k) continue;
        const auto size=panel(blas,r,mods,a,out,nullptr).at(0);
        if (!(size>0 && size<1.e12)) throw runtime_error("Invalid CI Gram workspace");
        bytes=std::max(bytes,size_t(size));
      }
      if (bytes<=budget) {
        scratch.resize(bytes);
        return;
      }
    }
    throw runtime_error("Insufficient memory for CI Gram");
  }

  void apply(cublasHandle_t blas,int states,const double* a,double* out,int mods) {
    if (!tile || !scratch.p || !a || !out || states<1 || states>65535)
      throw runtime_error("Invalid CI Gram application");
    for (int s=0;s<states;++s)
      for (int r=0;r<k;r+=tile)
        panel(blas,r,mods,a+size_t(s)*k*n,out+size_t(s)*n*n,scratch.p);
    check(cudaGetLastError());
    oz_ci::mirror_gram<<<dim3(n,states),256>>>(n,out);
    check(cudaGetLastError());
  }
};

#ifdef GUGA_FIXED_GRAM
// Fixed single-root comparison with dense FP64 and the production kernel.
inline void oz_gram(cublasHandle_t blas,int k,int n,const double* A) {
  if (k<1 || k>226512 || n<1 || n>144 || !A) throw runtime_error("Unsupported CI Gram input");
  const double one=1.,zero=0.;
  const int nn=n*n,mt=(n+7)/8;
  Buffer<> out(nn);

  // Use the production self-Gram launch and its occupancy-dependent split.
  int device=0,sm=0,warp=0,blocks=0;
  check(cudaGetDevice(&device));
  check(cudaDeviceGetAttribute(&warp,cudaDevAttrWarpSize,device));
  check(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device));
  check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,ci_gram::partial<true>,128,0));
  if (warp!=32 || blocks<1) throw runtime_error("Unsupported CI Gram device");
  const int capacity=std::max(1,std::min({k/n-1,(k+31)/32,65535}));
  const int splits=plan::gram_splits(k,mt*(mt+1)/2,sm*blocks*4,warp,capacity);
  const int chunk=((k+32*splits-1)/(32*splits))*32;
  Buffer<> partials(size_t(nn)*splits);
  auto tiled=[&] {
    ci_gram::partial<true><<<dim3((mt*mt+3)/4,splits),128>>>(
        n,n,k,A,size_t(k)*n,A,size_t(k)*n,partials.p,chunk);
    ci_gram::finish<true><<<(nn+255)/256,256>>>(n,nn,splits,partials.p,out.p);
    check(cudaGetLastError());
  };
  FullOzGram oz;
  oz.setup(blas,k,n,{13,18},A,out.p);
  std::printf("oz_gram_plan k=%d n=%d splits=%d chunk=%d partial_bytes=%zu tile=%d work_bytes=%zu\n",
              k,n,splits,chunk,partials.count*sizeof(double),oz.tile,oz.scratch.count);

  const char* names[]={"dgemm","dsyrk","tiled","oz13","oz18"};
  constexpr int routes=5,samples=10;
  auto apply=[&](int route) {
    if (route==0) {
      check(cublasDgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,n,n,k,&one,A,k,A,k,&zero,out.p,n));
      return;
    }
    if (route==2) return tiled();
    if (route==1) {
      check(cublasDsyrk(blas,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,n,k,&one,A,k,&zero,out.p,n));
      oz_ci::mirror_gram<<<dim3(n,1),256>>>(n,out.p);
      check(cudaGetLastError());
    } else oz.apply(blas,1,A,out.p,route==3 ? 13 : 18);
  };

  // A finite sentinel reveals missed writes even in implementations that
  // evaluate beta*C for beta=0. Check both triangles against dense FP64.
  vector<double> ref(nn),x(nn);
  for (int route=0;route<routes;++route) {
    check(cudaMemset(out.p,0x42,nn*sizeof(double)));
    apply(route);
    out.download(x.data(),nn);
    if (!route) {
      ref=x;
      for (double v:ref) if (!std::isfinite(v)) throw runtime_error("Nonfinite CI Gram reference");
      continue;
    }
    double a=0.,b=0.,d=0.;
    for (int i=0;i<nn;++i) {
      a+=ref[i]*ref[i]; b+=x[i]*x[i]; d+=(ref[i]-x[i])*(ref[i]-x[i]);
    }
    const double err=std::sqrt(d),scale=std::sqrt(std::max(a,b));
    const bool failed=!std::isfinite(a+b+d) || err>1.e-12*std::max(1.,scale);
    std::printf("oz_gram_check k=%d n=%d route=%s norm=%.17g abs=%.17g rel=%.17g "
                "failed=%d abs_fallback=%d\n",k,n,names[route],scale,err,
                scale ? err/scale : err,int(failed),int(!failed && err>1.e-12*scale));
  }

  // Rotate all five paths, then reverse the order. A sample always covers
  // all K panels, their accumulation, and any symmetry restoration.
  ci_probe::SampleEvent begin,end;
  const int repeat=std::min(32,std::max(1,100000/k));
  std::array<std::array<double,samples>,routes> ms{};
  for (int i=0;i<samples;++i) {
    for (int j=0;j<routes;++j) {
      const int route=(i+(i<routes ? j : routes-1-j))%routes;
      begin.record();
      for (int r=0;r<repeat;++r) apply(route);
      end.record();
      check(cudaEventSynchronize(end.event));
      float elapsed=0.;
      check(cudaEventElapsedTime(&elapsed,begin.event,end.event));
      ms[route][i]=double(elapsed)/repeat;
    }
    std::printf("oz_gram_ms k=%d n=%d sample=%d repeat=%d",k,n,i,repeat);
    for (int j=0;j<routes;++j) std::printf(" %s=%.9g",names[j],ms[j][i]);
    std::printf("\n");
  }
  std::printf("oz_gram_median_ms k=%d n=%d",k,n);
  for (int j=0;j<routes;++j) {
    std::sort(ms[j].begin(),ms[j].end());
    std::printf(" %s=%.9g",names[j],.5*(ms[j][samples/2-1]+ms[j][samples/2]));
  }
  std::printf("\n");
}
#endif // GUGA_FIXED_GRAM
} } // namespace bagel::gpu
#endif
