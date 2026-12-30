// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/ccsd.h>
#include <src/cc/ladder.h>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace bagel { namespace cc {

struct Workspace {
  size_t vectors, errors, r, scratch, ladder, words;
  LadderPlan plan;
  size_t feedback;
  Workspace(const Layout& l, int history, size_t budget, bool allow_gram=false,size_t triples=0)
    : vectors(0), errors(history*l.n), r(errors*2), scratch(r+l.n),
      ladder(scratch+std::max(residual_size(l.o,l.v),triples)),
      plan(l,budget>ladder ? budget-ladder : 0,allow_gram),feedback(triples) {
    words=ladder+plan.words;
  }
};

// CC3 reuses the entire CCSD residual scratch. Keep the two-channel
// ladder cache if possible, otherwise leave room for at least one stripe.
template<class Sizer>
Workspace ground_workspace(const Layout& l,const Options& opt,size_t budget,Sizer size) {
  Workspace base(l,opt.history,budget,opt.eom.roots!=0);
  if (!opt.cc3 || l.o==1 || l.v==1 || !base.plan.tile) return base;
  if (!l.oo) throw std::logic_error("CC3 requires retained DF factors");
  const size_t free=budget-base.scratch;
  const size_t stripe=4*l.I*l.P+l.v*(l.v*l.v+2*l.P);
  size_t need=base.plan.cached ? size(l,free-base.plan.words) : 0;
  if (!need && free>stripe) need=size(l,free-stripe);
  if (!need) base.plan.tile=0;
  return need ? Workspace(l,opt.history,budget,false,need) : base;
}

template<class Backend,class Feedback>
void iterate(Backend& B, const Options& opt, const Layout& l, const Workspace& w,
             const double* g, double* t, double* mem, Solution& sol, Feedback feedback) {
  using namespace std;
  const int depth=opt.history;
  vector<double> gram(depth*depth), column(depth), weights(depth);
  double previous=0;
  if (w.plan.cached || w.plan.gram_words) prepare_ladder(B,l,g+l.vv,B.work);
  cout << "CC_PLAN backend=" << (B.device ? "gpu":"cpu")
       << " ladder=" << w.plan.name() << " tile=" << w.plan.tile
       << " workspace_bytes=" << w.words*sizeof(double) << " history=" << depth
       << " ladder_bytes=" << w.plan.words*sizeof(double)
       << " paired_hole=" << paired::enabled(l.o,l.v)
       << " pair_columns=" << (paired::enabled(l.o,l.v) ? paired::z_width(B) : 0) << endl;
  B.start_iterations();
  int history=0;
  for (int iter=0;iter<opt.maxiter;++iter) {
    const int slot=history%depth, size=min(history+1,depth);
    double* r=mem+w.r;
    residual(B,l.o,l.v,t,t+l.x,g+l.oooo,g+l.ovoo,g+l.ovov,g+l.oovv,g+l.ovvv,
             g+l.fov,g+l.foo,g+l.fvv,r,r+l.x,mem+w.scratch);
    if (w.feedback) feedback(t,r,mem+w.scratch,w.feedback,iter==0);
    // Form a DIIS pair (Jacobi candidate, preconditioned residual).
    // Energy and convergence both refer to the current, unmodified vector.
    const double corr=B.update(t,r,mem+w.vectors+slot*l.n,mem+w.errors,slot,size,column.data());
    for (int i=0;i<size;++i) gram[i*depth+slot]=gram[slot*depth+i]=column[i];
    const double norm=sqrt(column[slot]), delta=corr-previous;
    if (!isfinite(corr) || !isfinite(norm)) throw runtime_error(opt.cc3 ? "CC3 nonfinite iterate":"CCSD nonfinite iterate");
    ostringstream line;
    line << setprecision(15) << "CC_ITER step=" << iter+1 << " corr=" << corr
         << " delta=" << delta << " norm=" << norm;
    cout << line.str() << endl;
    const bool converged=iter && abs(delta)<opt.threshold && norm<opt.norm_threshold;
    if (B.refine(norm,opt.norm_threshold,converged)) {
      // Re-evaluate the same amplitudes with the new arithmetic before
      // admitting any candidate or comparing energy changes again.
      history=0;
      continue;
    }
    if (converged) {
      sol.corr=corr;
      sol.iterations=iter+1;
      return;
    }
    ++history;
    previous=corr;
    diis(size,slot,depth,gram.data(),weights.data());
    B.mix(mem+w.vectors,size,weights.data(),t);
  }
  throw std::runtime_error(opt.cc3 ? "CC3 did not converge":"CCSD did not converge. Skipping triples");
}

} }
