// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/cc/host.h>
#include <src/cc/cc3_cpu.h>
#include <src/cc/eom_ritz.h>
#include <src/cc/eom_host.h>
#include <src/util/cuda/resources.h>

namespace bagel { namespace cc {
using namespace std;

void eom::host_davidson(const Plan& p,const EomOptions& opt,EomResult& result,Gaps gap,
                        const Vector& diag,int dim,const Vector& seeds,Action apply) {
  const size_t n=p.dim;
  unique_ptr<double[]> basis(new double[p.host-diag.size()]);
  double *V=basis.get(),*AV=V+p.space*n,*x=AV+p.space*n,*r=x+p.keep*n,*small=r+p.block*n;
  fill_n(V,n*dim,0.);
  for(int j=0;j<dim;++j) copy_n(seeds.data()+size_t(j)*gap.x,gap.x,V+j*n);
  HostVectors host;
  davidson(host,host,apply,opt,result,gap,diag.data(),dim,p.space,p.keep,V,AV,x,r,small);
}

// Solve a scaled affine least-squares problem. If residuals become
// dependent, retry with successively shorter histories (newest first).
void diis(int size, int slot, int depth, const double* gram, double* weights) {
  fill_n(weights,size,0.);
  auto index=[=](int i){ return (slot-i+size)%size; };
  for (int keep=size; keep>=2; --keep) {
    double scale=0;
    for (int i=0;i<keep;++i) scale=max(scale,gram[index(i)*depth+index(i)]);
    if (!(scale>0)) break;
    const int n=keep+1;
    double a[17*17], rhs[17]={};
    int piv[17], info;
    for (int i=0;i<keep;++i) {
      for (int j=0;j<keep;++j) a[i*n+j]=gram[index(i)*depth+index(j)]/scale;
      a[keep*n+i]=a[i*n+keep]=1;
    }
    a[n*n-1]=0;
    rhs[keep]=1;
    dgesv_(n,1,a,n,piv,rhs,n,info);
    if (info || !all_of(rhs,rhs+keep,[](double w){ return abs(w)<1.e3; })) continue;
    for (int i=0;i<keep;++i) weights[index(i)]=rhs[i];
    return;
  }
  weights[slot]=1;
}

namespace {
void run_eom(const Layout& l,const Options& opt,const double* g,Solution& sol,
             const eom::Plan& p,double* mem,size_t arena,bool reuse) {
  Host host{l,g,p.plan,mem+arena-p.plan.words};
  eom::solve(host,eom::HostVectors{},p,opt.eom,g,sol.t.data(),mem,sol.eom,reuse,
    [&](const double* u,double omega,double* s,double* work,size_t words,eom::Evaluation) {
      cc3::cpu_sigma(l,g,sol.t.data(),u,omega,s,work,words);
    });
}
}

// Check both phases before committing to the full ovvv transformation.
// A device CCSD can hand the converged T to a host EOM, but a failed
// device ground solve must be able to finish both phases on the host.
bool dense_eom_fits(const Layout& l,const Options& opt,size_t device_words,size_t overhead) {
  const size_t ram=opt.host_bytes/sizeof(double),base=l.count+l.n;
  if (ram<=base) return false;
  const size_t host=ram-base;
  const bool host_eom=eom::Plan(l,opt.eom,host).words!=0;
  if (host_eom && Workspace(l,opt.history,host,true).plan.tile) return true;
  const size_t resident=base+overhead;
  if (device_words<=resident) return false;
  const size_t device=device_words-resident;
  if (!Workspace(l,opt.history,device,true).plan.tile) return false;
  const size_t spare=ram-ram/8>resident ? ram-ram/8-resident : 0;
  return host_eom || eom::Plan(l,opt.eom,device,spare).words;
}

void solve_cpu(const Layout& l,const Options& opt,const double* g,Solution& sol) {
  const auto budget=opt.host_bytes/sizeof(double), base=l.count+l.n;
  const auto available=budget>base ? budget-base : 0;
  const Workspace w=ground_workspace(l,opt,available,cc3::cpu_words);
  if (!w.plan.tile) throw gpu::CapacityError(opt.cc3 ? "Insufficient host memory for CC3 residuals and triples" :
      "Insufficient host memory for CCSD residuals and one virtual stripe");
  const auto p=eom::response_plan(l,opt.eom,available,0,cc3::cpu_sigma_words);
  const bool reuse=p.shares_ladder(w.plan);
  const size_t arena=reuse ? max(w.words,p.words) : w.words;
  unique_ptr<double[]> mem(new double[arena]);
  Host host{l,g,w.plan,mem.get()+arena-w.plan.words};
  iterate(host,opt,l,w,g,sol.t.data(),mem.get(),sol,
      [&](const double* t,double* r,double* work,size_t words,bool first) {
        const auto start=chrono::steady_clock::now();
        cc3::cpu_residual(l,g,t,r,work,words,first);
        sol.feedback_seconds+=chrono::duration<double>(chrono::steady_clock::now()-start).count();
      });
  if (reuse) {
    const auto start=chrono::steady_clock::now();
    run_eom(l,opt,g,sol,p,mem.get(),arena,true);
    sol.eom.seconds=chrono::duration<double>(chrono::steady_clock::now()-start).count();
  }
}

void solve_eom_cpu(const Layout& l,const Options& opt,const double* g,Solution& sol) {
  const auto start=chrono::steady_clock::now();
  const auto budget=opt.host_bytes/sizeof(double), base=l.count+l.n;
  const auto p=eom::response_plan(l,opt.eom,budget>base ? budget-base : 0,0,cc3::cpu_sigma_words);
  if (!p.words) throw gpu::CapacityError(opt.cc3 ? "Insufficient host memory for EOM-CC3 response" :
                                       "Insufficient host memory for EOM-CCSD and one virtual stripe");
  unique_ptr<double[]> mem(new double[p.words]);
  run_eom(l,opt,g,sol,p,mem.get(),p.words,false);
  sol.eom.seconds=chrono::duration<double>(chrono::steady_clock::now()-start).count();
}
} }
