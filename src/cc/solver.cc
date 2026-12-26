// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/cc/host.h>
#include <src/util/cuda/resources.h>

namespace bagel { namespace cc {
using namespace std;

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

void solve_cpu(const Layout& l,const Options& opt,const double* g,Solution& sol) {
  const auto budget=opt.host_bytes/sizeof(double);
  const Workspace w(l,opt.history,budget>l.count+l.n ? budget-l.count-l.n : 0);
  if (!w.plan.tile) throw gpu::CapacityError("Insufficient host memory for CCSD residuals and one virtual stripe");
  unique_ptr<double[]> mem(new double[w.words]);
  Host host{l,g,w.plan,mem.get()+w.ladder};
  iterate(host,opt,l,w,g,sol.t.data(),mem.get(),sol);
}
} }
