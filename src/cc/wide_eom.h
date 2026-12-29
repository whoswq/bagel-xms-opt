// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/eom_host.h>
#include <src/cc/wide_plan.h>
#include <src/cc/wide_sigma.h>
#include <memory>

namespace bagel { namespace cc { namespace wide {

// DIIS, the ground-state residual and its arena die before EOM. Only
// immutable DF / ERI blocks, amplitudes, tile buffers and staging survive.
struct ExcitedPlan {
  size_t dim=0,block=0,work=0,ram=0,arena=0,saved=0,overlap=0;
  int space=0,keep=0;
  ExcitedPlan(const Plan& l,const Options& options,bool minimum_only=false) {
    const auto& e=options.eom;
    if (!e.roots) return;
    if (l.file_words)
      throw gpu::CapacityError("Insufficient RAM for EOM-CCSD ground state (disk offload disabled)");
    if (l.amps>size_t(std::numeric_limits<int>::max()))
      throw gpu::CapacityError("EOM-CCSD requires LP64 amplitude indices");
    dim=l.x+pairs(l.x);
    block=e.roots+1;
    work=wide_sigma_size(l.o,l.v);
    const size_t capacity=options.host_bytes/sizeof(double);
    const size_t live=l.extra+l.factors+l.integrals+l.amps;
    const size_t window=std::min<size_t>(l.x,256);
    const size_t reserve=2*block*l.x+window*(window+65)+2*l.x+16*e.space*e.space;
    const size_t budget=capacity-capacity/8;
    // No projected vector is live during an ordinary sigma product.
    // The direction is read from V in packed form. Reuse the dead
    // tail of the Jacobian workspace and the full image for projection.
    const size_t tail=wide_sigma_tail(l.o,l.v);
    const size_t available=tail+l.amps;
    const size_t base=live+reserve+work+l.amps;
    ram=base;
    if (ram>budget) throw gpu::CapacityError("Insufficient RAM for EOM-CCSD Jacobian");
    const int minimum=2*int(block);
    for (space=minimum_only ? minimum : e.space;space>=minimum;--space) {
      keep=std::min(2*int(block),space-int(block));
      const size_t ritz=(keep+block)*dim;
      saved=std::min(available,ritz);
      // AV is filled in ascending order. Until the last product its
      // final column is free. Borrow it for the expanded image when
      // the Ritz block fits entirely in the expired Jacobian tail.
      overlap=ritz<=tail ? dim : 0;
      arena=work+l.amps+ritz-saved-overlap;
      if (2*space*dim+ritz-saved-overlap<=budget-base) break;
    }
    if (space<minimum) throw gpu::CapacityError("Insufficient RAM for EOM-CCSD Davidson vectors");
    ram+=(2*space+keep+block)*dim-saved-overlap;
  }
  void print() const {
    std::cout<<"EOM_WIDE_PLAN space="<<space<<" vector_words="<<dim
             <<" mapped_bytes=0 ram_bytes="<<8*ram<<" ritz_reused_bytes="<<8*saved
             <<" image_reused_bytes="<<8*overlap<<" sigma_bytes="<<8*work<<std::endl;
  }
};

// With overlap the layout is [V | AV ... | image | work]. The image
// starts one column before the end of AV. Otherwise it is [V | AV |
// work | image | extra Ritz space]. Both layouts keep the fixed part
// of work intact during projection, restart and independent verification.
struct ExcitedBuffers {
  double *V,*AV,*s,*work,*x,*r;
  ExcitedBuffers(double* data,const Plan& l,const ExcitedPlan& p)
    : V(data), AV(V+p.space*p.dim),
      s(AV+p.space*p.dim+(p.overlap ? 0 : p.work)-p.overlap),
      work(p.overlap ? s+l.amps : AV+p.space*p.dim),
      x(AV+p.space*p.dim+p.arena-(p.keep+p.block)*p.dim), r(x+p.keep*p.dim) {}

  void compress(eom::HostVectors& host,const ExcitedPlan& p,eom::Gaps gap,
                const double* a,double* b) const {
    // The final compression cannot overwrite the expanded pairs that
    // other workers still read. The action has already finished.
    double* out=b==s ? x : b;
    host.map(p.dim,eom::Compress{gap,a,s,out});
    if (out!=b) host.copy(b,out,p.dim);
  }
};

// Size shared panels only after reserving the mandatory arrays of both
// phases. Otherwise a larger host budget can choose a wider tile and
// paradoxically make a previously feasible calculation fail.
inline Plan ground_plan(size_t o,size_t v,size_t q,size_t nao,const Options& opt,bool triples=false) {
  size_t panels=std::numeric_limits<size_t>::max();
  if (opt.eom.roots) {
    Options probe=opt;
    probe.host_bytes=std::numeric_limits<size_t>::max();
    const Plan full(o,v,q,nao,probe.host_bytes,opt.history,opt.gpu,false,panels,true);
    const ExcitedPlan minimum(full,probe,true);
    const size_t fixed=std::max(full.ram,minimum.ram)-full.extra;
    const size_t cap=opt.host_bytes/sizeof(double);
    const size_t budget=cap-cap/8;
    panels=budget>fixed ? budget-fixed : 0;
  }
  return Plan(o,v,q,nao,opt.host_bytes,opt.history,opt.gpu,triples,panels,opt.eom.roots>0);
}

inline void solve_excited(Engine& engine,const Data& d,const Plan& l,const ExcitedPlan& p,
                          const Options& options,const double* t,EomResult& result) {
  const auto begin=std::chrono::steady_clock::now();
  const EomOptions& opt=options.eom;
  std::unique_ptr<double[]> vectors(new double[2*p.space*p.dim+p.arena]);
  std::unique_ptr<double[]> stripe(new double[residual_extra(d)]);
  std::vector<double> diag(l.x),small(p.space*p.space);
  const int dim=std::min<size_t>(l.x,2*p.block);
  const ExcitedBuffers buf(vectors.get(),l,p);
  double* V=buf.V;
  const auto seeds=eom::guess(d.o,d.v,d.eps,d.ovov,d.oovv,dim,d.oovv_packed);
  std::fill_n(V,dim*p.dim,0.);
  for (int i=0;i<dim;++i) std::copy_n(seeds.data()+i*l.x,l.x,V+i*p.dim);
  const eom::Gaps gap{int(l.o),int(l.v),int(l.x),d.eps};
  eom::HostVectors host;
  const int moduli=opt.threshold>=1.e-10 ? options.iteration_moduli : 0;
  engine.begin_eom(d,moduli);
  wide_prepare(engine,d,t,buf.work,diag.data(),stripe.get());
  engine.search_precision(moduli);
  auto apply=[&](const double* a,double* b,eom::Pass pass) {
    if (pass==eom::Pass::verify && !result.moduli) result.moduli=engine.search_precision(0);
    wide_sigma(engine,d,t,a,buf.s,buf.work,stripe.get(),pass==eom::Pass::seed,true);
    buf.compress(host,p,gap,a,b);
  };
  eom::davidson(host,host,apply,opt,result,gap,diag.data(),dim,p.space,p.keep,V,buf.AV,buf.x,buf.r,small.data(),true);
  engine.end_ccsd();
  result.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
}

} } }
