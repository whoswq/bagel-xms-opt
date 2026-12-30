// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/cuda/ozaki.cuh>
#include <iostream>

namespace bagel { namespace adc {

// Row-major FP64 inputs and outputs. The caller creates a separate route
// for each eligible phase and bypasses it for the final residual.
class Accelerate {
  static constexpr int moduli=gpu::ozaki::Policy::critical;
  gpu::ozaki::Stats stats;
  gpu::Buffer<unsigned char> work;
  size_t budget=0;
#ifdef BAGEL_GEMMUL8
  struct Tile {
    int m,n,k;
    char ta,tb;
    bool enabled;
  };
  std::vector<Tile> tested;
#endif

 public:
  explicit Accelerate(size_t budget_bytes) {
#ifdef BAGEL_GEMMUL8
    if (!budget_bytes) return;
    int dev,major,minor;
    gpu::check(cudaGetDevice(&dev));
    gpu::check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev));
    gpu::check(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev));
    if (10*major+minor>=75) budget=budget_bytes;
#else
    (void)budget_bytes;
#endif
  }
  size_t calls() const { return stats.ozaki_calls; }
  size_t bytes() const { return work.count; }
  void report(const char* stage="adc") const {
    std::cout<<"ADC_ACCEL stage="<<stage<<" moduli="<<moduli
             <<" probes="<<stats.ozaki_probes<<" rejected="<<stats.ozaki_rejected
             <<" int8_calls="<<calls()<<" native_calls="<<stats.fp64_calls
             <<" reuse="<<stats.ozaki_reuse<<" max_error="<<stats.ozaki_error
             <<" first_ratio="<<stats.ozaki_ratio<<" scratch="<<bytes()<<std::endl;
  }

  void mm(cublasHandle_t h,char ta,char tb,int m,int n,int k,double alpha,
          const double* a,int lda,const double* b,int ldb,double beta,double* c) {
    using gpu::check;
    const bool at=ta=='T',bt=tb=='T';
    const auto A=at ? CUBLAS_OP_T:CUBLAS_OP_N;
    const auto B=bt ? CUBLAS_OP_T:CUBLAS_OP_N;
    auto left=[&](int i,int l) {return a+(at ? size_t(l)*lda+i:size_t(i)*lda+l);};
    auto right=[&](int j,int l) {return b+(bt ? size_t(j)*ldb+l:size_t(l)*ldb+j);};
    auto native=[&](int i,int j,int l,int r,int s,int d) {
      if (!r || !s || !d) return;
      const double add=l ? 1.:beta;
      check(cublasDgemm(h,B,A,s,r,d,&alpha,right(j,l),ldb,left(i,l),lda,
                        &add,c+size_t(i)*n+j,n));
      ++stats.fp64_calls;
    };
    auto fallback=[&] { native(0,0,0,m,n,k); };
#ifndef BAGEL_GEMMUL8
    fallback();
#else
    namespace probe=gpu::ozaki::detail;
    if (!budget || alpha!=1. || (beta!=0. && beta!=1.) || std::min({m,n,k})<512 ||
        double(m)*n*k<2.e9) return fallback();
    // Offset arithmetic inside the library must fit a local LP64 panel.
    const size_t na=at ? size_t(k-1)*lda+m : size_t(m-1)*lda+k;
    const size_t nb=bt ? size_t(n-1)*ldb+k : size_t(k-1)*ldb+n;
    if (std::max({na,nb,size_t(m)*n})>size_t(std::numeric_limits<int>::max()))
      return fallback();
    // Cover as much work as possible with one repeated shape. A cap of
    // t leaves x % t elements on DGEMM. Split into ceil(x/t) panels
    // instead when rounding down to a multiple of 128 improves coverage.
    auto balance=[](int x,int t) {
      const int panels=1+(x-1)/t;
      const int width=(x/panels)/128*128;
      return width>=512 && width*panels>t*(x/t) ? width:t;
    };
    int rows=std::min(m,4096),cols=std::min(n,4096),depth=std::min(k,8192);
    int r,s,d;
    bool across_rows;
    const double one=1.,zero=0.;
    // GEMMul8 sees C^T=B^T A^T. Reuse its first operand (B^T) across
    // i, or its second (A^T) across j. The last two flags only skip
    // scaling after the first tile of this inner loop, never across calls.
    auto product=[&](int i,int j,int l,double add,double* dst,int ld,void* buf) {
      return gemmul8::gemm<double>(h,B,A,s,r,d,&one,right(j,l),ldb,left(i,l),lda,
          &add,dst,ld,moduli,true,buf,nullptr,nullptr,across_rows,!across_rows,
          across_rows && i!=0,!across_rows && j!=0);
    };
    size_t aligned=0,need=0;
    for (;;) {
      // 8192 also bounds the signed INT8 dot well inside INT32. Query
      // actual padding, encodings, and CRT workspace before any writes.
      if (std::min({rows,cols,depth})<512) return fallback();
      r=balance(m,rows);
      s=balance(n,cols);
      d=balance(k,depth);
      across_rows=m/r>=n/s;
      if (double(r)*s*d<5.e8) return fallback();
      const double query=product(0,0,0,0.,c,n,nullptr).at(0);
      if (!(query>0 && query<1.e12)) return fallback();
      aligned=(size_t(query)+255)&~size_t(255);
      need=aligned+2*sizeof(double)*r*s;
      if (need<=budget) break;
      const int side=std::max(rows,cols);
      int& shrink=(depth>=2*side || depth>4096) ? depth : (rows>=cols ? rows:cols);
      shrink=(shrink*3/4)/128*128;
    }
    auto shape=std::find_if(tested.begin(),tested.end(),[&](const Tile& t) {
      return t.m==r && t.n==s && t.k==d && t.ta==ta && t.tb==tb;
    });
    if (shape!=tested.end() && !shape->enabled) return fallback();
    try {
      work.resize(need);
    } catch (const std::runtime_error&) {
      if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
      budget=0;
      return fallback();
    }
    cudaStream_t stream;
    check(cublasGetStream(h,&stream));
    // The only padded input is the lower panel of the resolvent. Its
    // skipped columns are initialized and included in the range check.
    if (!probe::safe(stream,work.p,a,na,b,nb)) return fallback();
    if (shape==tested.end()) {
      // Validate the pure product, independent of beta*C. Neither timing
      // trial mutates the destination; rejection retries one whole DGEMM.
      double* trial=reinterpret_cast<double*>(work.p+aligned);
      double* ref=trial+size_t(r)*s;
      probe::Event start,mid,end;
      // Exclude the one-off library and kernel initialization from the
      // first timing decision. Always encode both operands of a probe.
      if (!stats.ozaki_probes) {
        product(0,0,0,0.,trial,s,work.p);
        check(cudaGetLastError());
      }
      start.record(stream);
      product(0,0,0,0.,trial,s,work.p);
      check(cudaGetLastError());
      mid.record(stream);
      check(cublasDgemm(h,B,A,s,r,d,&one,b,ldb,a,lda,&zero,ref,s));
      end.record(stream);
      const auto diff=probe::validate(stream,work.p,size_t(r)*s,ref,trial);
      const double err=diff.error/std::max(1.,diff.scale);
      const double oz=mid.since(start),fp64=end.since(mid);
      if (!stats.ozaki_probes && oz>0) stats.ozaki_ratio=fp64/oz;
      ++stats.ozaki_probes;
      stats.ozaki_error=std::max(stats.ozaki_error,err);
      const bool valid=diff.finite && err<=1.e-12;
      if (!valid) ++stats.ozaki_rejected;
      const bool use=valid && oz>0 && 1.05*oz<fp64;
      tested.push_back({r,s,d,ta,tb,use});
      if (!use) return fallback();
    }
    const int full_m=m/r*r,full_n=n/s*s,full_k=k/d*d;
    const int outer=across_rows ? n/s:m/r,inner=across_rows ? m/r:n/s;
    for (int l=0;l<full_k;l+=d)
      for (int panel=0;panel<outer;++panel)
        for (int p=0;p<inner;++p) {
          const int i=(across_rows ? p:panel)*r;
          const int j=(across_rows ? panel:p)*s;
          product(i,j,l,l ? one:beta,c+size_t(i)*n+j,n,work.p);
          check(cudaGetLastError());
          ++stats.ozaki_calls;
          stats.ozaki_reuse+=p!=0;
        }
    // Each edge is a single native contraction. Never probe one-off tail
    // shapes or add beta*C twice at a split reduction boundary.
    native(0,0,full_k,full_m,full_n,k-full_k);
    native(0,full_n,0,full_m,n-full_n,k);
    native(full_m,0,0,m-full_m,n,k);
#endif
  }
};

} }
