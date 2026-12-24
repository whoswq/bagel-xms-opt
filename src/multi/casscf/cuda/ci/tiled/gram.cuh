// SPDX-License-Identifier: GPL-3.0-or-later
// Ordered-generator Gram. Test the actual rows, leading dimension, precision
// and workspace before choosing any alternate path. No new large buffers.
#pragma once

namespace tiled {
using namespace bagel::gpu;

static __global__ void mirror(int k,double* matrix) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if (p<k*k && p%k<p/k) matrix[p]=matrix[p/k+(p%k)*k];
}

struct Gram {
  enum { dense=0, triangle=1, automatic=2, crt=3 };
  int selected=-1;
  int moduli=13; // historical standalone probes
  bool guarded=false;
  size_t work=0;
  static constexpr int bound=65536;

  void add(cublasHandle_t blas,int mode,int k,int len,double* panel,double* dst,
           bool first,bool last,void* scratch,size_t bytes,int tail) {
    const double one=1.,zero=0.;
    auto product=[&](int route,double* out,bool clear,bool finish) {
      const auto* beta=clear ? &zero : &one;
      if (route==dense) {
        check(cublasDgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,k,k,len,&one,panel,len,panel,len,beta,out,k));
        return;
      }
      if (route==triangle) {
        check(cublasDsyrk(blas,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,k,len,&one,panel,len,beta,out,k));
      } else {
#ifdef BAGEL_GEMMUL8
        for (int start=0;start<len;start+=bound) {
          const int depth=std::min(bound,len-start);
          gemmul8::syrk<double>(blas,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,k,depth,
              &one,panel+start,len,start ? &one : beta,out,k,moduli,true,scratch);
        }
#else
        throw runtime_error("Missing GEMMul8");
#endif
      }
      if (finish) mirror<<<(k*k+255)/256,256>>>(k,out);
      check(cudaGetLastError());
    };
    if (selected<0 && mode!=automatic) selected=mode;
#ifdef BAGEL_GEMMUL8
    if (guarded && (selected<0 || selected==crt) && scratch) {
      cudaStream_t stream;
      check(cublasGetStream(blas,&stream));
      if (!ozaki::detail::safe(stream,scratch,panel,size_t(len)*k)) {
        // Continue updating only the lower triangle when a prior tile
        // used SYRK. Its final mirror restores the full matrix.
        selected=triangle;
      }
    }
#endif
    if (selected<0) {
      bool possible=false;
#ifdef BAGEL_GEMMUL8
      if (scratch && bytes) {
        possible=true;
        for (int height : {len,tail}) {
          for (int depth : {std::min(height,bound),height%bound}) {
            if (!depth) continue;
            auto size=gemmul8::syrk<double>(blas,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,
                k,depth,&one,panel,height,&zero,dst,k,moduli,true,nullptr);
            if (size.empty() || !(size[0]>0. && size[0]<=bytes)) possible=false;
            else work=std::max(work,size_t(size[0]));
          }
        }
      }
#endif
      selected=dense;
      Buffer<> candidate(k*k);
      vector<double> x(k*k),ref(k*k);
      double best=0.;
      for (int route : {dense,triangle,crt}) {
        if (route==crt && !possible) continue;
        product(route,candidate.p,true,true);
        candidate.download(x.data(),x.size());
        if (!route) ref=x;
        double d=0.,a=0.,b=0.;
        for (size_t i=0;i<x.size();++i) {
          const double diff=x[i]-ref[i];
          d+=diff*diff; a+=ref[i]*ref[i]; b+=x[i]*x[i];
        }
        if (!std::isfinite(a) || !(a>0.)) {
          if (route==dense && a==0.) break;
          throw runtime_error("Invalid FP64 Gram reference");
        }
        const double error=std::sqrt(d/std::max(a,b));
        const auto start=Clock::now();
        for (int r=0;r<3;++r) product(route,candidate.p,true,true);
        check(cudaDeviceSynchronize());
        const double t=std::chrono::duration<double>(Clock::now()-start).count()/3;
        const bool valid=std::isfinite(b+error) && error<=1.e-13;
        std::printf("gram_trial route=%d rows=%d sec=%.8g relative=%.12g eligible=%d\n",
                    route,len,t,error,int(valid));
        // Require headroom over measurement noise. Always keep the dense
        // FP64 reference available, including on a failed accuracy trial.
        if (valid && (!route || t<.95*best)) { best=t; selected=route; }
      }
      std::printf("gram_selected=%d work_bytes=%zu reused_workspace=%zu\n",selected,work,bytes);
    }
    product(selected,dst,first,last);
  }
};
} // namespace tiled
