// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "cc3_input.h"
#include <bitset>

namespace cc3_test {
// Tiny fixed-N_alpha=N_beta sector. The index of a coefficient is the
// occupation bit string with alpha orbitals followed by beta orbitals.
struct Determinants {
  const int o, v, n, dim, ref;
  std::vector<int> states;
  static int count(int mask) { return std::bitset<32>(mask).count(); }

  Determinants(int occ,int vir)
      : o(occ),v(vir),n(o+v),dim(1<<(2*n)),ref(((1<<o)-1)*((1<<n)+1)) {
    for (int d=0;d<dim;++d)
      if (count(d>>n)==o && count(d&((1<<n)-1))==o) states.push_back(d);
  }

  // y += scale E_pq x. Select a single spin for external projections.
  void apply(int p,int q,double scale,const Vec& x,Vec& y,int spin=-1) const {
    for (int s=0;s<2;++s) {
      if (spin>=0 && s!=spin) continue;
      const int to=1<<(p+n*s), from=1<<(q+n*s);
      for (int d:states) if ((d&from) && x[d]!=0.) {
        const int hole=d^from;
        if (hole&to) continue;
        const int parity=count(hole&(from-1))+count(hole&(to-1));
        y[hole|to]+=(parity%2 ? -scale : scale)*x[d];
      }
    }
  }

  Vec exp_t1(Vec x,const Vec& t,double sign) const {
    Vec term=x;
    for (int k=1;k<=2*std::min(o,v);++k) {
      Vec next(dim);
      for (int i=0;i<o;++i) for (int a=0;a<v;++a)
        apply(o+a,i,sign*t[i*v+a]/k,term,next);
      for (int d:states) x[d]+=next[d];
      term.swap(next);
    }
    return x;
  }

  Vec singles(const Vec& x,const Vec& u) const {
    Vec y(dim);
    for (int i=0;i<o;++i) for (int a=0;a<v;++a)
      apply(o+a,i,u[i*v+a],x,y);
    return y;
  }

  Vec t2(const Vec& x,const Vec& t) const {
    Vec y(dim);
    for (int i=0;i<o;++i) for (int a=0;a<v;++a) {
      Vec z(dim);
      apply(o+a,i,1.,x,z);
      for (int j=0;j<o;++j) for (int b=0;b<v;++b)
        apply(o+b,j,.5*t[o*v+((i*o+j)*v+a)*v+b],z,y);
    }
    return y;
  }

  // Construct H with the specified diagonal Fock. The last one-body
  // term removes the contraction in E_pq E_rs.
  Vec transformed(const Sample& sample,const Vec& x) const {
    const auto& t=sample.t;
    const auto& g=sample.g;
    const auto& l=sample.l;
    Vec z=exp_t1(x,t,1.),y(dim);
    for (int p=0;p<n;++p) for (int s=0;s<n;++s) {
      double h=p==s ? g[l.eps+p] : 0.;
      for (int i=0;i<o;++i) h+=sample.eri(p,i,i,s)-2.*sample.eri(p,s,i,i);
      for (int a=0;a<n;++a) h-=.5*sample.eri(p,a,a,s);
      apply(p,s,h,z,y);
      Vec tmp(dim);
      apply(p,s,1.,z,tmp);
      for (int a=0;a<n;++a) for (int b=0;b<n;++b)
        apply(a,b,.5*sample.eri(a,b,p,s),tmp,y);
    }
    return exp_t1(y,t,-1.);
  }
};
}
