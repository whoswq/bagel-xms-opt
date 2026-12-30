// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/solver.h>
#include <numeric>
#include <random>

namespace cc3_test {
using Vec = std::vector<double>;

// The project compares full tensor norms, including both directions of
// a symmetric excitation. Check singles and doubles independently.
inline double check_norms(const bagel::cc::Layout& l,const Vec& actual,const Vec& ref) {
  double worst=0.;
  for (size_t begin:{size_t(0),l.x}) {
    const size_t end=begin ? l.n : l.x;
    double diff=0.,a=0.,b=0.;
    for (size_t i=begin;i<end;++i) {
      const double d=actual[i]-ref[i];
      diff+=d*d;
      a+=actual[i]*actual[i];
      b+=ref[i]*ref[i];
    }
    const double scaled=std::sqrt(diff/std::max({1.,a,b}));
    if (!(scaled<=1.e-11)) throw std::runtime_error("CC3 residual Frobenius check failed");
    worst=std::max(worst,scaled);
  }
  return worst;
}

// Symmetric DF factors, canonical orbital energies and pair-symmetric T2.
// A nonzero initial residual detects overwrites during triples accumulation.
struct Sample {
  const int n,q;
  const bagel::cc::Layout l;
  Vec g,factors,t,r;

  const double* df(int p,int s) const { return factors.data()+(p*n+s)*q; }
  double eri(int i,int j,int a,int b) const {
    return std::inner_product(df(i,j),df(i,j)+q,df(a,b),0.);
  }

  Sample(int o,int v,bool first,double scale=.2)
      : n(o+v),q(7),l(o,v,q,true),g(l.count),factors(n*n*q),t(l.n),r(l.n) {
    std::mt19937 rng(37*o+v);
    std::uniform_real_distribution<double> value(-scale,scale);
    for (int p=0;p<n;++p) {
      g[l.eps+p]=.23*(p-o+.5);
      for (int s=0;s<=p;++s) for (int k=0;k<q;++k)
        factors[(p*n+s)*q+k]=factors[(s*n+p)*q+k]=value(rng);
    }
    for (int i=0;i<o;++i) {
      if (l.oo) {
        std::copy_n(df(i,0),o*q,g.data()+l.oo+i*o*q);
        std::copy_n(df(i,o),v*q,g.data()+l.ov+i*v*q);
      }
      for (int a=0;a<v;++a) {
        const int ia=i*v+a;
        t[ia]=first ? 0. : value(rng);
        for (int j=0;j<o;++j) {
          for (int k=0;k<o;++k) g[l.ovoo+(ia*o+j)*o+k]=eri(i,o+a,j,k);
          for (int b=0;b<v;++b) {
            g[l.ovov+ia*l.x+j*v+b]=eri(i,o+a,j,o+b);
            if (ia>=j*v+b) t[l.x+((i*o+j)*v+a)*v+b]=t[l.x+((j*o+i)*v+b)*v+a]=value(rng);
          }
        }
        for (int b=0;b<v;++b) for (int c=0;c<v;++c)
          g[l.ovvv+(ia*v+b)*v+c]=eri(i,o+a,o+b,o+c);
      }
    }
    for (int a=0;a<v;++a) std::copy_n(df(o+a,o),v*q,g.data()+l.vv+a*v*q);
    for (double& x:r) x=value(rng);
  }
};
}
