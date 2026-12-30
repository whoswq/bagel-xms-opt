// SPDX-License-Identifier: GPL-3.0-or-later
// Check the folded right EOM-CC3 triples contribution against determinant
// projections. Use a 1e-12 absolute tolerance for the different sum orders.
#include <src/cc/cc3_cpu.h>
#include "cc3_determinants.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using cc3_test::Vec;

using cc3_test::Determinants;

Vec difference(Vec x,const Vec& y) {
  for (size_t k=0;k<x.size();++k) x[k]-=y[k];
  return x;
}

// H1=e^-T1 H e^T1 and dH1=[H1,R1]. Evaluate all commutators in the
// determinant basis, without spatial spin factors or dressed ERIs.
// See Paul et al., doi:10.1021/acs.jctc.0c00686, eq. (23) of arXiv:2007.01088.
Vec reference(const cc3_test::Sample& sample,const Vec& u,double omega) {
  const auto& l=sample.l;
  const int o=l.o,v=l.v;
  const Vec &g=sample.g, &t=sample.t;
  const Determinants D(o,v);
  const int n=D.n;
  auto h1=[&](const Vec& x) { return D.transformed(sample,x); };
  auto dh=[&](const Vec& x) {
    return difference(h1(D.singles(x,u)),D.singles(h1(x),u));
  };
  Vec ref(D.dim),t3(D.dim),r3(D.dim);
  ref[D.ref]=1.;
  const Vec h0=h1(ref),t20=D.t2(ref,t);
  const Vec nt=difference(h1(t20),D.t2(h0,t));
  const Vec nr1=difference(dh(t20),D.t2(dh(ref),t));
  const Vec nr2=difference(h1(D.t2(ref,u)),D.t2(h0,u));
  // P3 [H1,R1] vanishes by operator rank. The remaining terms are
  // [[H1,R1],T2] and [H1,R2]. [F,R3] gives -(E0^F-E3^F) R3.
  for (int d:D.states) if (D.count(d&~D.ref)==3) {
    double den=0.;
    for (int p=0;p<2*n;++p)
      den+=g[l.eps+p%n]*(((D.ref>>p)&1)-((d>>p)&1));
    t3[d]=nt[d]/den;
    r3[d]=(nr1[d]+nr2[d])/(den+omega);
  }
  // P1,2 ([H1,R3]+[[H1,T3],R1]) = P1,2 (H1 R3 + [H1,R1] T3).
  Vec hr=h1(r3);
  const Vec extra=dh(t3);
  for (int d:D.states) hr[d]+=extra[d];
  Vec expected=sample.r;
  for (int i=0;i<o;++i) for (int a=0;a<v;++a) {
    Vec s(D.dim);
    D.apply(o+a,i,1.,ref,s,0);
    expected[i*v+a]+=std::inner_product(s.begin(),s.end(),hr.begin(),0.);
    for (int j=0;j<o;++j) for (int b=0;b<v;++b) {
      Vec d(D.dim);
      D.apply(o+b,j,1.,s,d,1);
      expected[l.x+((i*o+j)*v+a)*v+b]+=std::inner_product(d.begin(),d.end(),hr.begin(),0.);
    }
  }
  return expected;
}

// At zero frequency the exact folded action is the directional derivative
// of the ground-state feedback. Along t+h*u the numerator is quartic at
// most and the projection is linear. Use a centered stencil exact through
// degree five, with a large step to limit subtraction error.
Vec derivative(const cc3_test::Sample& sample,const Vec& u) {
  using namespace bagel::cc;
  const auto& l=sample.l;
  Vec work(cc3::cpu_words(l,1ul<<20)),out=sample.r;
  constexpr double h=.25;
  constexpr double weight[]={45.,-9.,1.};
  for (int k=1;k<=3;++k) for (int sign:{1,-1}) {
    Vec t=sample.t,r(l.n);
    for (size_t i=0;i<l.n;++i) t[i]+=k*sign*h*u[i];
    cc3::cpu_residual(l,sample.g.data(),t.data(),r.data(),work.data(),work.size(),false);
    for (size_t i=0;i<l.n;++i) out[i]+=sign*weight[k-1]*r[i]/(60*h);
  }
  return out;
}

double compare(const cc3_test::Sample& sample,const Vec& actual,const Vec& expected,
               double omega,int mode,const char* check) {
  const auto& l=sample.l;
  double worst=0.;
  for (size_t i=0;i<l.n;++i) {
    const double diff=std::abs(actual[i]-expected[i]);
    if (!(diff<1.e-12)) {
      std::cerr<<"EOM-CC3 "<<check<<" mismatch o="<<l.o<<" v="<<l.v<<" mode="<<mode
               <<" omega="<<omega<<" element="<<i<<" error="<<diff<<'\n';
      throw std::runtime_error("EOM-CC3 triples check failed");
    }
    worst=std::max(worst,diff);
  }
  cc3_test::check_norms(l,actual,expected);
  return worst;
}
}

int main() {
  using namespace bagel::cc;
  double worst=0.,central=0.;
  int cases=0,zero=0;
  // Empty triples, repeated labels, distinct labels, non-square axes.
  const int shapes[][2]={{1,3},{3,1},{2,2},{2,3},{3,2},{3,3},{2,4},{4,2}};
  for (auto [o,v]:shapes) for (bool first:{true,false}) {
    const cc3_test::Sample sample(o,v,first);
    const auto& l=sample.l;
    if (o>1 && v>1) {
      // Independent count: one invariant ovov block, two sets of four
      // transformed panels, one set of retained DF factors and scratch.
      const size_t panels=l.x*l.x+4*l.x*(l.o*l.o+l.v*l.v);
      const size_t minimum=panels+cc3::dress_words(l)+std::max(cc3::dress_words(l),cc3::worker_words(l));
      if (cc3::cpu_sigma_words(l,minimum)!=minimum || cc3::cpu_sigma_words(l,minimum-1))
        throw std::runtime_error("Incorrect CC3 response workspace bound");
    }
    // An independent singlet trial vector. Symmetrize the doubles in pairs.
    std::mt19937 rng(97*o+v);
    std::uniform_real_distribution<double> amplitude(-.3,.3);
    Vec trial(l.n);
    for (double& x:trial) x=amplitude(rng);
    for (int i=0;i<o;++i) for (int j=0;j<o;++j)
      for (int a=0;a<v;++a) for (int b=0;b<v;++b)
        trial[l.x+((i*o+j)*v+a)*v+b]=trial[l.x+((j*o+i)*v+b)*v+a];
    for (int mode:{1,2,3}) {
      Vec u=trial;
      if (mode==1) std::fill(u.begin()+l.x,u.end(),0.);
      if (mode==2) std::fill_n(u.begin(),l.x,0.);
      for (double omega:{0.,.27,-.44}) {
        Vec sigma=sample.r;
        Vec work(cc3::cpu_sigma_words(l,1ul<<20),std::numeric_limits<double>::quiet_NaN());
        cc3::cpu_sigma(l,sample.g.data(),sample.t.data(),u.data(),omega,
                       sigma.data(),work.data(),work.size());
        worst=std::max(worst,compare(sample,sigma,reference(sample,u,omega),omega,mode,"determinant"));
        if (omega==0.) {
          central=std::max(central,compare(sample,sigma,derivative(sample,u),omega,mode,"derivative"));
          ++zero;
        }
        ++cases;
      }
    }
  }
  std::cout<<"CC3_SIGMA_CHECK cases="<<cases<<" max_abs="<<worst
           <<" zero_frequency="<<zero<<" central_max_abs="<<central<<'\n';
}
