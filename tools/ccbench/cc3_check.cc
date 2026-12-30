// SPDX-License-Identifier: GPL-3.0-or-later
// Check each FP64 triples increment against direct Slater determinant
// projections. Use a 1e-12 absolute tolerance for the different sum orders.
#include <src/cc/cc3_cpu.h>
#include "cc3_determinants.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {
using cc3_test::Vec;

using cc3_test::Determinants;

double check(int o,int v,bool first) {
  using namespace bagel::cc;
  cc3_test::Sample sample(o,v,first);
  const Layout& l=sample.l;
  const Vec &g=sample.g, &t=sample.t;
  Vec& r=sample.r;
  const Determinants D(o,v);
  const int n=D.n;
  auto h1=[&](const Vec& x) { return D.transformed(sample,x); };
  // T3 |0> = P3 [H1,T2] |0> / (E0^F - E3^F).
  Vec ref(D.dim),triples(D.dim);
  ref[D.ref]=1.;
  const Vec left=h1(D.t2(ref,t)),right=D.t2(h1(ref),t);
  for (int d:D.states) if (D.count(d&~D.ref)==3) {
    double den=0.;
    for (int p=0;p<2*n;++p)
      den+=g[l.eps+p%n]*(((D.ref>>p)&1)-((d>>p)&1));
    triples[d]=(left[d]-right[d])/den;
  }
  // P1,2 [H1,T3]|0> = P1,2 H1 T3|0>. Project on alpha and alpha-beta.
  const Vec hr=h1(triples);
  Vec expected=r;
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
  // The production buffer aliases old CCSD intermediates.
  Vec work(cc3::cpu_words(l,1ul<<20),std::numeric_limits<double>::quiet_NaN());
  cc3::cpu_residual(l,g.data(),t.data(),r.data(),work.data(),work.size(),first);
  const double scaled=cc3_test::check_norms(l,r,expected);
  std::cout<<"CC3_DET_NORM o="<<o<<" v="<<v<<" first="<<first<<" scaled="<<scaled<<'\n';
  double worst=0.;
  for (size_t k=0;k<l.n;++k) {
    const double error=std::abs(r[k]-expected[k]);
    if (!(error<1.e-12)) {
      std::cerr<<"CC3 mismatch o="<<o<<" v="<<v<<" first="<<first
               <<" element="<<k<<" error="<<error<<'\n';
      throw std::runtime_error("CC3 determinant check failed");
    }
    worst=std::max(worst,error);
  }
  return worst;
}
}

int main() {
  double worst=0.;
  // Empty triples, repeated labels only, and multiple distinct triples.
  const int shapes[][2]={{1,3},{3,1},{2,2},{2,3},{3,2},{3,3},{2,4},{4,2}};
  int cases=0;
  for (auto [o,v]:shapes) for (bool first:{true,false}) {
    worst=std::max(worst,check(o,v,first));
    ++cases;
  }
  std::cout<<"CC3_DET_CHECK cases="<<cases<<" max_abs="<<worst<<'\n';
}
