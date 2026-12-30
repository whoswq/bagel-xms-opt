// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/cc3.h>
#include <src/cc/cuda/cc3.cuh>

namespace bagel { namespace cc { namespace cc3 {

// DIIS monitors the Jacobi step, not the bare residual. Put the
// incremental triples error in the same units before testing resolution.
__global__ void weight_probe(int o,int v,size_t n,const double* eps,double* delta) {
  const int x=o*v;
  for (size_t k=blockDim.x*blockIdx.x+threadIdx.x;k<n;k+=gridDim.x*blockDim.x) {
    if (k<x) delta[k]/=eps[k/v]-eps[o+k%v];
    else {
      const int z=k-x,b=z%v,a=z/v%v,j=z/(v*v)%o,i=z/(v*v*o);
      delta[k]/=eps[i]+eps[j]-eps[o+a]-eps[o+b];
    }
  }
}

inline size_t search_words(const Layout& l) {
  // Two validation vectors, range flag, and single precision inputs.
  return 2*l.n+1+(panel_words(l)+l.x*l.x+1)/2;
}
inline size_t feedback_words(const Layout& l,size_t budget,bool fast) {
  const size_t prefix=panel_words(l);
  if (budget<prefix+dress_words(l)) return 0;
  const size_t batch=gpu_words(l,budget-prefix);
  if (!batch) return 0;
  const size_t tail=fast && l.x>=128 && budget-prefix-batch>=search_words(l) ? search_words(l) : 0;
  return prefix+std::max(batch+tail,dress_words(l));
}

struct Search {
  Route route;
  int steps=0,native_steps=0,rechecks=0,reused=0;
  bool active=false,last=false,rejected=false,paired=false;
  size_t extra=0;
  double noise=0.,previous=0.;
  int stalled=0;
  double *anchor=nullptr,*integer=nullptr;
  int split_steps=0;
  int history=0;

  // Only extrapolate the triples increment, never the CCSD equations.
  // Reject a long extrapolation or a change outside the secant direction.
  bool predict(cublasHandle_t h,const Layout& l,const double* t,double* r,
               double* tmp,double tol) {
    using gpu::check;
    if (!active || !anchor || history<2 || reused>=2 || previous>8*tol || noise>.5*tol)
      return false;
    const int n=l.n;
    const double *a=anchor,*b=anchor+2*n;
    const double minus=-1.;
    check(cublasDcopy(h,n,t,1,tmp,1));
    check(cublasDaxpy(h,n,&minus,b,1,tmp,1));
    check(cublasDcopy(h,n,b,1,tmp+n,1));
    check(cublasDaxpy(h,n,&minus,a,1,tmp+n,1));
    double den,num,dist;
    check(cublasDdot(h,n,tmp+n,1,tmp+n,1,&den));
    check(cublasDdot(h,n,tmp,1,tmp+n,1,&num));
    gpu::device_traffic().d2h+=2*sizeof(double);
    if (!(den>0. && std::isfinite(den) && std::abs(num)<.75*den)) return false;
    const double m=-num/den,p=1.-m;
    check(cublasDaxpy(h,n,&m,tmp+n,1,tmp,1));
    check(cublasDnrm2(h,n,tmp,1,&dist));
    gpu::device_traffic().d2h+=sizeof(double);
    if (!(dist<3*tol && num*num/den<64*tol*tol)) return false;
    check(cublasDaxpy(h,n,&p,b+n,1,r,1));
    check(cublasDaxpy(h,n,&m,a+n,1,r,1));
    ++reused;
    last=true;
    return true;
  }

  bool refine(double norm,double tolerance,bool done) {
    stalled=last && previous>0. && norm>=.95*previous ? stalled+1 : 0;
    previous=norm;
    // A resolved search can run until the first candidate. Switch
    // earlier for tight tolerances or a stalled sequence of steps.
    const bool resolved=1.5*noise<=tolerance;
    if (done || stalled>=2 || (!resolved && norm<=8*std::max(tolerance,noise))) active=false;
    if (!done || !last) return false;
    // Re-evaluate the same amplitudes in FP64 with fresh DIIS history.
    ++rechecks;
    return true;
  }

  void apply(cublasHandle_t h,const Layout& l,const double* eps,const double* t2,
             Panels p,double* r,size_t words,bool first,bool fast) {
    using gpu::check;
    using device_detail::grid;
    using device_detail::threads;
    if (first && fast && l.x>=128 && words>=search_words(l)+gpu_words(l,words))
      extra=search_words(l);
    const size_t batch=words-extra;
    double* saved=p.scratch+batch;
    const bool trial=first && extra;
    double reference_ms=0.;
    last=false;
    auto native=[&] {
      gpu_residual(h,l,eps,t2,p.pairs,p.vvvo,p.ovoo,p.ovvv,p.ooov,r,r+l.x,p.scratch,batch,
                   first,route,trial ? &reference_ms : nullptr,trial ? integer : nullptr);
      if (route.split) {
        // The integer route is confined to the initial increment. The
        // final residual and every refinement use native FP64.
        route.split=false;
        double norm=0.;
        check(cublasDnrm2(h,l.n,r,1,&norm));
        gpu::device_traffic().d2h+=sizeof(double);
        if (std::isfinite(norm)) {
          ++split_steps;
          return;
        }
        check(cudaMemcpyAsync(r,saved,l.n*sizeof(double),cudaMemcpyDeviceToDevice));
        gpu_residual(h,l,eps,t2,p.pairs,p.vvvo,p.ovoo,p.ovvv,p.ooov,r,r+l.x,
                     p.scratch,batch,false,route,&reference_ms);
        std::cout<<"CC3_TENSOR_RETRY reason=nonfinite"<<std::endl;
      }
      ++native_steps;
    };
    if (!trial && !active) return native();
    double* candidate=saved+l.n;
    if (trial) {
      check(cudaMemcpyAsync(saved,r,l.n*sizeof(double),cudaMemcpyDeviceToDevice));
      check(cudaMemsetAsync(candidate,0,l.n*sizeof(double)));
      native();
    }
    int* flag=reinterpret_cast<int*>(candidate+l.n);
    float* vals=reinterpret_cast<float*>(candidate+l.n+1);
    float* amps=vals+panel_words(l);
    const auto start=gpu::Clock::now();
    check(cudaMemsetAsync(flag,0,sizeof(int)));
    convert<<<grid(panel_words(l)),threads>>>(panel_words(l),p.pairs,vals,flag);
    check(cudaGetLastError());
    convert<<<grid(l.x*l.x),threads>>>(l.x*l.x,t2,amps,flag);
    check(cudaGetLastError());
    int bad;
    check(cudaMemcpy(&bad,flag,sizeof(int),cudaMemcpyDeviceToHost));
    gpu::device_traffic().d2h+=sizeof(int);
    if (bad) {
      rejected=true;
      active=false;
      if (!trial) native();
      return;
    }
    // Use unpadded batches for the search. The final FP64 path keeps
    // the group selected by the first, full-precision iteration.
    double* dst=trial ? candidate : r;
    if (!trial && anchor && previous<=1.e-5 && reused<2) {
      if (history++) check(cudaMemcpyAsync(anchor,anchor+2*l.n,2*l.n*sizeof(double),cudaMemcpyDeviceToDevice));
      check(cudaMemcpyAsync(anchor+2*l.n,t2-l.x,l.n*sizeof(double),cudaMemcpyDeviceToDevice));
      dst=anchor+3*l.n;
      check(cudaMemsetAsync(dst,0,l.n*sizeof(double)));
    } else history=0;
    auto view=[&](double* ptr){ return vals+(ptr-p.pairs); };
    auto launch=[&](size_t available,bool probe) {
      device_detail::execute<1,float>(h,l,eps,amps,vals,view(p.vvvo),view(p.ovoo),
               view(p.ovvv),view(p.ooov),dst,dst+l.x,p.scratch,available,false,probe,l.o<=16,0,paired);
    };
    if (!trial) {
      launch(batch,false);
      const double one=1.;
      if (dst!=r) check(cublasDaxpy(h,l.n,&one,dst,1,r,1));
      ++steps;
      last=true;
      return;
    }
    // Cold cuBLAS module loading can dominate a small molecule. Warm up
    // one orbit in scratch, charge casts and the whole batch to the probe.
    // The solver timer still includes the warm-up and both trial paths.
    const double casts=std::chrono::duration<double,std::milli>(gpu::Clock::now()-start).count();
    const device_detail::Plan plan(l,batch);
    // A wider virtual contraction pays for its extra panel only on
    // short sides and batches composed entirely of distinct triples.
    if (l.v<=64 && l.o*(l.o-1)*(l.o-2)>=plan.slots) {
      auto measure=[&](bool pair) {
        paired=pair;
        launch(plan.fixed+6*plan.unit,true);
        check(cudaStreamSynchronize(nullptr));
        const auto t=gpu::Clock::now();
        launch(batch,true);
        check(cudaStreamSynchronize(nullptr));
        return std::chrono::duration<double>(gpu::Clock::now()-t).count();
      };
      const double plain=measure(false),wide=measure(true);
      paired=wide<.97*plain;
    } else launch(plan.fixed+6*plan.unit,true);
    check(cudaStreamSynchronize(nullptr));
    const auto warm=gpu::Clock::now();
    launch(batch,false);
    check(cudaStreamSynchronize(nullptr));
    const double ms=casts+std::chrono::duration<double,std::milli>(gpu::Clock::now()-warm).count();
    // Compare the increment alone. A large background CCSD residual
    // must not hide a poor approximation to the triples feedback.
    const double minus=-1.,one=1.;
    double norm,error;
    check(cublasDaxpy(h,l.n,&minus,r,1,saved,1));
    check(cublasDnrm2(h,l.n,saved,1,&norm));
    check(cublasDaxpy(h,l.n,&one,saved,1,candidate,1));
    check(cublasDnrm2(h,l.n,candidate,1,&error));
    weight_probe<<<grid(l.n),threads>>>(l.o,l.v,l.n,eps,candidate);
    check(cudaGetLastError());
    check(cublasDnrm2(h,l.n,candidate,1,&noise));
    gpu::device_traffic().d2h+=3*sizeof(double);
    rejected=!(std::isfinite(norm) && norm>0 && std::isfinite(error) && error<=1.e-5*norm
               && std::isfinite(noise));
    active=!rejected && ms<.9*reference_ms;
    std::cout<<"CC3_PROBE "<<(split_steps ? "split_ms=" : "fp64_ms=")<<reference_ms<<" fp32_ms="<<ms
             <<" difference="<<error<<" reference="<<norm<<" weighted_error="<<noise
             <<" paired="<<paired<<" selected="<<active<<std::endl;
  }
};

// A ground-state speed/accuracy probe only makes the integer route a
// candidate. Check the entire frequency-dependent increment at the first
// Ritz vector before using it in subsequent nonlinear iterations.
struct ResponseSearch {
  GroundCache ground;
  gpu::Buffer<> storage;
  bool tried=false,selected=false,single=false;
  int actions=0,single_actions=0;
  double noise=0.;

  void prepare(const Layout& l,size_t budget,size_t words) {
    const size_t batch=words-response_prefix(l);
    const int slots=device_detail::Plan(l,batch).slots;
    const auto extra=tensor::words(l.v,slots);
    if (!extra || 2*l.n+extra>budget) return;
    const auto coarse=shifted_words(l);
    const auto need=2*l.n+std::max(extra,coarse);
    try { storage.resize(need<=budget ? need : 2*l.n+extra); }
    catch (const std::runtime_error&) {
      if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
    }
  }

  template<class Backend>
  void apply(Backend& B,cublasHandle_t h,const Layout& l,const double* g,const double* t,
             const double* u,double omega,double* s,double* work,size_t words,bool compact,bool verify,
             double residual) {
    using gpu::check;
    auto run=[&](Backend& ops,double* dst,double* split,double* coarse=nullptr) {
      return gpu_sigma(ops,h,l,g,t,u,omega,dst,work,words,compact,split,verify ? nullptr : &ground,coarse);
    };
    const bool use_single=single && std::isfinite(residual) && residual>std::max(1.e-6,64*noise);
    if (verify || !storage.p || (tried && !selected && !use_single)) {
      run(B,s,nullptr);
      return;
    }
    const double one=1.,minus=-1.;
    double* ref=storage.p;
    double* candidate=ref+l.n;
    auto norm=[&](const double* a) {
      double value;
      check(cublasDnrm2(h,l.n,a,1,&value));
      gpu::device_traffic().d2h+=sizeof(double);
      return value;
    };
    check(cudaMemsetAsync(candidate,0,l.n*sizeof(double)));
    if (!tried) {
      tried=true;
      prime_ground(B,h,l,g,t,work,words,compact,ground);
      check(cudaMemsetAsync(ref,0,l.n*sizeof(double)));
      check(cudaStreamSynchronize(nullptr));
      const auto start=gpu::Clock::now();
      run(B,ref,nullptr);
      const double scale=norm(ref);
      const auto mid=gpu::Clock::now();
      run(B,candidate,candidate+l.n);
      check(cudaStreamSynchronize(nullptr));
      const auto stop=gpu::Clock::now();
      check(cublasDaxpy(h,l.n,&minus,ref,1,candidate,1));
      const double error=norm(candidate);
      selected=std::isfinite(scale) && scale>0. && error<=1.e-12*scale && stop-mid<.95*(mid-start);
      std::cout<<"EOM_CC3_TENSOR reference="<<scale<<" difference="<<error
               <<" selected="<<selected<<std::endl;
      if (2*l.n+shifted_words(l)<=storage.count) {
        check(cudaMemsetAsync(candidate,0,l.n*sizeof(double)));
        check(cudaStreamSynchronize(nullptr));
        const auto begin=gpu::Clock::now();
        const bool ok=run(B,candidate,nullptr,candidate+l.n);
        check(cudaStreamSynchronize(nullptr));
        const auto elapsed=gpu::Clock::now()-begin;
        check(cublasDaxpy(h,l.n,&minus,ref,1,candidate,1));
        noise=norm(candidate);
        single=ok && std::isfinite(scale) && scale>0. && noise<=1.e-5*scale
               && elapsed<.9*(selected ? stop-mid : mid-start);
        std::cout<<"EOM_CC3_FP32 reference="<<scale<<" difference="<<noise
                 <<" selected="<<single<<std::endl;
      }
      check(cublasDaxpy(h,l.n,&one,ref,1,s,1));
      return;
    }
    const bool ok=use_single ? run(B,candidate,nullptr,candidate+l.n) : run(B,candidate,candidate+l.n);
    if (!ok || !std::isfinite(norm(candidate))) {
      single=false;
      selected=false;
      std::cout<<"EOM_CC3_RETRY reason=range_or_nonfinite"<<std::endl;
      run(B,s,nullptr);
      return;
    }
    check(cublasDaxpy(h,l.n,&one,candidate,1,s,1));
    if (use_single) ++single_actions;
    else ++actions;
  }
};
} } }
