// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/cc/driver.h>
#include <src/cc/method.h>
#include <src/cc/solver.h>
#include <src/cc/triples.h>
#include <src/df/df.h>
#include <src/util/constants.h>
#include <src/util/cuda/options.h>
#include <src/util/cuda/resources.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/f77.h>
#include <chrono>
#include <iomanip>
#include <sstream>

namespace bagel { namespace cc {
namespace wide {
double solve(const PTree&,const Reference&,const Matrix&,int,const Options&,bool);
}
namespace {
using namespace std;
using Clock = chrono::steady_clock;
using gpu::dispatch::read;

size_t budget(const PTree& input, const string& name) {
  const int mib = read(input, name, 0);
  if (mib < 0) throw invalid_argument(name + " must be nonnegative");
  return size_t(mib) << 20;
}

void transform(const Reference& ref, const Matrix& fock, const Layout& l, int core,
               double* g) {
  const size_t o=l.o, v=l.v, n=o+v, q=l.q;
  const MatView c = ref.coeff()->slice(core, core+n);
  // Use the final, unshifted Fock, never the eigenvalues of an intermediate DIIS iterate.
  Matrix f = *ref.coeff() % fock * *ref.coeff();
  double offdiag=0;
  for (size_t i=0;i<n;++i) {
    for (size_t j=0;j<n;++j) {
      const double a=f(i+core,j+core);
      if (!isfinite(a)) throw runtime_error("Nonfinite RHF Fock matrix");
      if (i==j) g[l.eps+i]=a;
      else offdiag=max(offdiag,abs(a));
    }
  }
  if (offdiag > 1.e-7)
    throw runtime_error("CC requires canonical RHF orbitals. Tighten HF convergence and disable level shifts.");
  const double gap = *min_element(g+o,g+n) - *max_element(g,g+o);
  if (!(gap>1.e-10)) throw runtime_error("CC singular denominator or inverted RHF gap");
  cout << scientific << setprecision(6) << "CC_REFERENCE gap=" << gap << " max_offdiag=" << offdiag << endl;

  // (pq|Q) J^(-1/2). BAGEL stores the auxiliary index contiguously.
  auto half = ref.geom()->df()->compute_half_transform(c);
  auto full = half->compute_second_transform(c);
  half.reset();
  auto white=full->apply_J();
  full.reset();
  if (white->block().size()!=1 || white->block(0)->size()!=n*n*q)
    throw runtime_error("CC requires a single local DF block");
  const double* b=white->block(0)->data();
  vector<double> tmp(l.oo ? 0 : (o*o+l.x)*q);
  double* oo=l.oo ? g+l.oo : tmp.data();
  double* ov=l.ov ? g+l.ov : oo+o*o*q;
  double* vv=g+l.vv;
  for (size_t i=0;i<o;++i) {
    copy_n(b+i*n*q, o*q, oo+i*o*q);
    copy_n(b+(i*n+o)*q, v*q, ov+i*v*q);
  }
  for (size_t a=0;a<v;++a) copy_n(b+((a+o)*n+o)*q, v*q, vv+a*v*q);
  white.reset();
  auto gram = [q](size_t m,size_t n,const double* a,const double* b,double* dst) {
    dgemm_("T","N",n,m,q,1.,b,q,a,q,0.,dst,n);
  };
  gram(o*o,o*o,oo,oo,g+l.oooo);
  gram(l.x,o*o,ov,oo,g+l.ovoo);
  gram(l.x,l.x,ov,ov,g+l.ovov);
  gram(o*o,v*v,oo,vv,g+l.oovv);
  gram(l.x,v*v,ov,vv,g+l.ovvv);
}
} // namespace

double energy(const PTree& input, const Reference& ref, const Matrix& fock, Startup* task) {
  using namespace std;
  const auto start=Clock::now();
  auto geom=ref.geom();
  if (mpi__->size()!=1 || !geom->df() || !geom->df()->data2() || ref.nact() ||
      ref.coeffB() || !ref.coeff() || !isfinite(ref.energy(0)))
    throw runtime_error("CC requires single-rank molecular closed-shell DF-RHF");
  const int core=read(input,"ncore",read(input,"frozen",false) ? geom->num_count_ncore_only()/2 : 0);
  if (core<0 || core>=ref.nocc() || ref.nvirt()<=0) throw invalid_argument("Invalid CC frozen core or virtual space");
  const size_t occ=ref.nocc()-core,vir=ref.nvirt(),aux=geom->df()->naux();
  const auto method=to_lower(input.get<string>("title"));
  const bool do_t=method=="ccsd(t)" && occ>1 && vir>1;
  const size_t cap=budget(input,"host_mib");
  const size_t available=thread_budget::available_extra_worker_bytes(0, size_t(4)<<30);
  Options opt{read(input,"maxiter",60),read(input,"diis_size",7),read(input,"thresh",1.e-10),
              read(input,"thresh_norm",1.e-8),cap ? min(cap,available) : available,
              budget(input,"device_mib"),read(input,"memory_fraction",.9),read(input,"device",0),read(input,"gpu",false)};
  const auto mode=gpu::dispatch::precision(input,opt.gpu ? "fast" : "fp64");
  opt.cc3=is_cc3(method);
  const gpu::ozaki::Policy policy(mode);
  if (!opt.gpu && !policy.fp64) throw invalid_argument("CPU CC uses FP64");
  opt.setup_moduli=policy.setup;
  opt.iteration_moduli=policy.iteration;
  if (opt.maxiter<1 || opt.history<1 || opt.history>16 || !(opt.threshold>0 && opt.norm_threshold>0 &&
      isfinite(opt.threshold) && isfinite(opt.norm_threshold)) || !(opt.fraction>0 && opt.fraction<=1) || opt.device<0)
    throw invalid_argument("Invalid CC convergence, DIIS or device setting");
#ifndef BAGEL_CUDA
  if (opt.gpu) throw runtime_error("CC GPU requested in CPU build");
#endif
  const auto storage=read(input,"storage",string("auto"));
  if (storage!="auto" && storage!="tiled") throw invalid_argument("Unknown CC storage mode");
  const size_t lp=numeric_limits<int>::max();
  const bool oversized=occ>46340 || vir>46340 || occ*vir*(1+occ*vir)>lp ||
      occ*vir*vir*vir>lp || occ*occ*occ*occ>lp || occ*occ*occ*vir>lp ||
      (occ+vir)*(occ+vir)>lp/max<size_t>(1,aux);
  if (is_eom(method)) {
    // Packed Davidson indices and local BLAS dimensions must fit int.
    // The total extent of ovvv need not fit when rebuilt from DF panels.
    if (occ>46340 || vir>46340 || occ*vir*(1+occ*vir)>lp)
      throw gpu::CapacityError("EOM excitation space exceeds the supported index range");
    auto& e=opt.eom;
    e.roots=read(input,"nroots",1);
    e.maxiter=read(input,"eom_maxiter",e.maxiter);
    e.threshold=read(input,"eom_thresh",e.threshold);
    e.space=read(input,"eom_space",e.space);
    if (read(input,"nspin",0)!=0 || e.roots<1 || size_t(e.roots)>occ*vir ||
        e.maxiter<1 || e.space>256 || e.space<2*(e.roots+1) ||
        !(e.threshold>0 && isfinite(e.threshold)))
      throw invalid_argument("EOM requires singlets, 1 <= nroots <= ov, "
          "2*(nroots+1) <= eom_space <= 256 and positive iteration limit and threshold");
  }
  auto tiled=[&]() {
    if (task && task->valid()) task->get();
    return wide::solve(input,ref,fock,core,opt,do_t);
  };
  if (storage=="tiled" || oversized) {
    if (opt.cc3) throw gpu::CapacityError("CC3 requires dense LP64 integrals and amplitudes");
    return tiled();
  }
  const Layout l(occ,vir,aux,opt.cc3);
  const size_t n=l.o+l.v;
  const size_t transform_work=sizeof(double)*((geom->nbasis()+n)*n*l.q + ref.coeff()->size()*2);
  const size_t extra=do_t ? triples_host_bytes(l.o,l.v) : 0;
  const size_t base=(l.count+l.n)*sizeof(double);
  const bool transform_fits=base<=opt.host_bytes && max(extra,transform_work)<=opt.host_bytes-base;
  if (!opt.cc3 && opt.eom.roots && (!transform_fits || !dense_eom_fits(l,opt))) {
    bool fits=false;
#ifdef BAGEL_CUDA
    if (opt.gpu && transform_fits) {
      if (task && task->valid()) task->get();
      fits=dense_eom_fits_gpu(l,opt);
    }
#endif
    if (!fits) {
      cout<<"CC_STORAGE mode=tiled reason="<<(transform_fits ? "solver_capacity":"transform_capacity")<<endl;
      return tiled();
    }
  }
  if (!transform_fits)
    throw gpu::CapacityError("Insufficient host memory for CC integral transformation or triples");
  cout << "CC_DIM o=" << l.o << " v=" << l.v << " q=" << l.q << " frozen=" << core
       << " host_budget=" << opt.host_bytes << " base_bytes=" << base << endl;
  vector<double> g(l.count);
  transform(ref,fock,l,core,g.data());
  Solution sol;
  sol.t.resize(l.n);
  for (size_t i=0;i<l.o;++i)
    for (size_t j=0;j<l.o;++j)
      for (size_t a=0;a<l.v;++a)
        for (size_t b=0;b<l.v;++b)
          sol.t[l.x+((i*l.o+j)*l.v+a)*l.v+b]=g[l.ovov+(i*l.v+a)*l.x+j*l.v+b]/
              (g[i]+g[j]-g[l.o+a]-g[l.o+b]);
  const auto prepared=Clock::now();
#ifdef BAGEL_CUDA
  if (opt.gpu) {
    auto ready=task && task->valid() ? task->get() : nullptr;
    sol.gpu=solve_gpu(l,opt,g.data(),sol,do_t,ready.get());
  }
#endif
  if (!sol.gpu) solve_cpu(l,opt,g.data(),sol);
  const auto converged=Clock::now();
  bool on_device=sol.triples_done;
  double et=sol.triples_energy;
  if (do_t && !sol.triples_done)
    et=triples(l.o,l.v,g.data(),sol.t.data(),sol.t.data()+l.x,g.data()+l.ovov,
                          g.data()+l.ovoo,g.data()+l.ovvv,nullptr,opt.gpu,opt.device_bytes,on_device,opt.fraction,opt.device);
  const auto done=Clock::now();
  const double total=ref.energy(0)+sol.corr+et;
  if (!isfinite(total)) throw runtime_error("Nonfinite CC energy");
  ostringstream report;
  report << setprecision(17) << "CC_RESULT method=" << method << " backend=" << (sol.gpu?"gpu":"cpu")
         << " triples=" << (l.oo ? (sol.gpu?"gpu":"cpu") : do_t ? (on_device?"gpu":"cpu") : "skipped")
         << " converged=1 iterations=" << sol.iterations << " hf=" << ref.energy(0) << " corr=" << sol.corr
         << " et=" << et << " total=" << total << " transform_s=" << chrono::duration<double>(prepared-start).count()
         << (opt.cc3 ? " cc3_s=" : " ccsd_s=")
         << chrono::duration<double>(converged-prepared).count()-sol.triples_seconds-sol.eom.seconds;
  if (opt.cc3) report << " feedback_s=" << sol.feedback_seconds;
  else report << " triples_s=" << chrono::duration<double>(done-converged).count()+sol.triples_seconds;
  report << " o=" << l.o << " v=" << l.v << " precision=" << (sol.gpu ? mode : "fp64");
  cout << report.str() << endl;
  if (opt.eom.roots) {
    if (sol.eom.omega.empty()) solve_eom_cpu(l,opt,g.data(),sol);
    report_eom(sol.eom,total,sol.eom.gpu ? "gpu":"cpu");
  }
  return total;
}

void report_eom(const EomResult& e,double total,const char* backend) {
  using namespace std;
  ostringstream roots;
  roots << setprecision(17);
  for (size_t k=0;k<e.omega.size();++k) {
    const double excited=total+e.omega.at(k);
    if (!isfinite(excited)) throw runtime_error("Nonfinite EOM energy");
    roots << "EOM_ROOT root=" << k+1 << " omega=" << e.omega[k] << " eV=" << e.omega[k]*au2eV__
          << " total=" << excited << " residual=" << e.residual.at(k) << '\n';
  }
  roots << "EOM_RESULT backend=" << backend << " converged=1 nroots=" << e.omega.size()
        << " iterations=" << e.iterations << " matvecs=" << e.matvecs
        << " eom_s=" << e.seconds << " precision=" << (e.moduli ? (e.moduli==14 ? "fast":"accurate") : "fp64")
        << " verification=fp64"
        << " vectors=" << (e.gpu && !e.host_vectors ? "device" : "host");
  cout << roots.str() << endl;
}
} }
