// SPDX-License-Identifier: GPL-3.0-or-later
// From the project root, compile with c++ -O2 -std=c++17 -I. tools/ccbench/triples_check.cc
#include <src/cc/triples_spin.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace bagel::cc::triples_detail;
constexpr int o=5, v=7, ov=o*v;

template<bool Fock, bool Dual>
void compare(int width,std::mt19937& rng,int& tested,double& worst) {
  // Use arbitrary, even non-symmetric, G and T2. Only W cubes with
  // identical ordered outer labels share storage, as in prepare().
  const int span=v*v*v*width;
  std::vector<double> raw(o*o*o*span),g(ov*ov),t1(ov),t2(ov*ov),f(ov);
  std::uniform_real_distribution<double> value(-1.,1.);
  for (auto p : {&raw,&g,&t1,&t2,&f})
    for (double& y : *p) y=value(rng);
  for (int i=1;i<o;++i) for (int j=0;j<=i;++j) for (int k=0;k<=j && k<i;++k) {
    const int labels[]={i,j,k};
    const double* w[6];
    for (int p=0;p<6;++p) {
      const auto& order=permutations[p];
      const int slot=(labels[order[0]]*o+labels[order[1]])*o+labels[order[2]];
      w[p]=raw.data()+slot*span;
    }
    for (int a=1;a<v;++a) for (int b=0;b<=a;++b) for (int c=0;c<=b && c<a;++c) {
      const auto* doubles=Fock?t2.data():nullptr;
      const auto* fock=Fock?f.data():nullptr;
      const double ref=spin_sum<Fock,Dual,false>(o,v,i,j,k,a,b,c,w,t1.data(),doubles,g.data(),fock,width);
      const double got=spin_sum<Fock,Dual,true>(o,v,i,j,k,a,b,c,w,t1.data(),doubles,g.data(),fock,width);
      const double err=std::abs(got-ref);
      if (!(err<=1.e-12*(1.+std::abs(ref)))) throw std::runtime_error("triples projection mismatch");
      ++tested;
      worst=std::max(worst,err);
    }
  }
}
}

int main() {
  std::mt19937 rng(42);
  int tested=0;
  double worst=0.;
  for (int width : {1,3}) {
    compare<false,false>(width,rng,tested,worst);
    compare<false,true>(width,rng,tested,worst);
    compare<true,false>(width,rng,tested,worst);
    compare<true,true>(width,rng,tested,worst);
  }
  std::cout << "CC_TRIPLES_CHECK cases=" << tested << " max_abs=" << worst << '\n';
}
