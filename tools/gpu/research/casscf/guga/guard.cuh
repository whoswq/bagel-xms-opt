// SPDX-License-Identifier: GPL-3.0-or-later
// Diagnostic for full ordered self-Grams. Included after gram.cuh.
#pragma once
struct GuardedGram {
#ifdef BAGEL_GEMMUL8
  FullOzGram oz;
#endif
  int calls=0,selected=0;
  void apply(CasCiGram& fp,cublasHandle_t blas,int n,int k,const double* a,double* out,
             int states,bool verify) {
    const int stride=n*k;
    auto reference=[&] { fp.apply(blas,n,n,k,a,stride,a,stride,out,states); };
#ifdef BAGEL_GEMMUL8
    if (calls++ && !verify) {
      if (selected) oz.apply(blas,states,a,out,selected);
      else reference();
      return;
    }
    // verify always returns native FP64. guard also returns FP64 on its
    // first call, then uses a measured and checked candidate, if available.
    reference();
    Buffer<> candidate(states*n*n),error(states);
    vector<double> host_error(states);
    ci_probe::SampleEvent t[3];
    t[0].record(); reference(); t[1].record();
    check(cudaEventSynchronize(t[1].event));
    const double base=t[1].us(t[0]);
    double best=base;
    for (int mods:{13,14,18}) {
      oz.setup(blas,k,n,{mods},a,candidate.p);
      if (calls==1) oz.apply(blas,states,a,candidate.p,mods);
      t[1].record(); oz.apply(blas,states,a,candidate.p,mods); t[2].record();
      check(cudaEventSynchronize(t[2].event));
      const double us=t[2].us(t[1]);
      ci_probe::errors<<<states,256>>>(n*n,out,candidate.p,error.p);
      check(cudaGetLastError());
      error.download(host_error.data(),states);
      double worst=0.;
      for (double e:host_error) worst=std::isfinite(e) ? std::max(worst,e) : INFINITY;
      const bool ok=worst<=1.e-12;
      std::printf("  GUGA_OZ call=%d mods=%d states=%d fp64_us=%.3f oz_us=%.3f "
                  "max_error=%.12g failed=%d scratch=%zu\n",
                  calls,mods,states,base,us,worst,int(!ok),oz.scratch.count);
      // Keep an additional decimal digit of margin on the real trial.
      if (!verify && us<best && plan::prefer_trial(fp.hardware,base,us,worst<=1.e-13)) {
        selected=mods;
        best=us;
      }
    }
    if (selected) oz.setup(blas,k,n,{selected},a,candidate.p);
    else if (!verify) oz.scratch.clear();
    if (calls==1) std::printf("  GUGA_OZ_SELECTED mods=%d verify=%d\n",selected,int(verify));
#else
    reference();
#endif
  }
};
