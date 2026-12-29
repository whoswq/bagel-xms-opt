// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/cuda/ozaki.cuh>
#include <src/cc/solver.h>
#include <iostream>
#include <memory>

namespace bagel { namespace cc {
namespace {

// Setup and iteration share the same workspace budget, with one live route.
struct Precision {
  const Options& opt;
  size_t budget, peak=0;
  int moduli=0;
  std::unique_ptr<gpu::ozaki::Route> route;
  bool setup=true,eom=false,in_action=false;
  bool seed=false, kept=false;
  int seed_steps=0;
  explicit Precision(const Options& options,size_t bytes) : opt(options),budget(bytes) {
    select(opt.setup_moduli);
  }
  void select(int m) {
    moduli=m;
    if (m) route.reset(new gpu::ozaki::Route(1,budget,m));
  }
  void finish() {
    if (!route) return;
    const auto& s=route->stats;
    peak=std::max(peak,route->bytes());
    std::cout << "CC_PRECISION stage=" << (eom ? "eom" : setup ? "setup" : "iteration") << " moduli=" << moduli
              << " probes=" << s.ozaki_probes << " rejected=" << s.ozaki_rejected
              << " int8_calls=" << s.ozaki_calls << " native_calls=" << s.fp64_calls
              << " encoded_reuse=" << s.ozaki_reuse << " max_error=" << s.ozaki_error << " first_ratio=" << s.ozaki_ratio
              << " scratch=" << route->bytes() << std::endl;
    route.reset();
    moduli=0;
  }
  void start_iterations() {
    finish();
    setup=false;
    seed=opt.iteration_moduli==14;
    select(opt.iteration_moduli);
  }
  bool refine(double norm,double threshold,bool converged) {
    const bool need_exact=seed && converged;
    if (norm<=32*threshold || converged) seed=false;
    if (!route || !route->stats.ozaki_calls) return need_exact;
    if (moduli!=14 && !converged) return false;
    if (moduli==14 && norm>32*threshold && !converged) return false;
    const int next=moduli==14 ? gpu::ozaki::Policy::correction : 0;
    // The current unconverged correction can be used before promotion.
    // Keep history only for well-resolved, accepted products. A final
    // FP64 re-evaluation of the same amplitudes remains mandatory.
    const bool keep=next && !converged && !route->stats.ozaki_rejected &&
                    !route->stats.ozaki_abs_fallback && route->stats.ozaki_error<1.e-13;
    finish();
    select(next);
    if (keep) {
      kept=true;
      std::cout << "CC_PROMOTE moduli=" << next << " history=keep" << std::endl;
      return false;
    }
    std::cout << "CC_RECHECK moduli=" << next << " history=reset" << std::endl;
    return true;
  }
  bool eligible(int m,int n,int k,double alpha) const {
    return route && (!eom || in_action) && alpha==1. && std::min(m,n)>=128 && k>=128 &&
           double(m)*n*k>=gpu::ozaki::Route::default_min_work;
  }
};

} // namespace
} }
