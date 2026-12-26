// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone check of the two packed contractions against direct sums.
// c++ -std=c++17 -O2 -I. tools/ccbench/paired_check.cc
#include <src/cc/paired.h>
#include <iostream>
#include <random>

namespace {
using namespace bagel::cc;
using Vec=std::vector<double>;

// Emulate both the CPU row loop and the CUDA single-entry loop.
template<bool Entries> struct Scalar {
  static constexpr bool device=Entries;
  Layout l;
  LadderPlan plan;
  double* work;
  template<class F> void map(size_t count,F f) {
    for (size_t i=0;i<count;++i) f(i);
  }
  void batch(char a,char b,size_t m,size_t n,size_t k,double alpha,const double* left,
             const double* right,double beta,double* dst,size_t count,size_t sa,size_t sb) {
    for (size_t t=0;t<count;++t)
      for (size_t i=0;i<m;++i)
        for (size_t j=0;j<n;++j) {
          double sum=0.;
          for (size_t r=0;r<k;++r)
            sum+=left[t*sa+(a=='T'?r*m+i:i*k+r)]*right[t*sb+(b=='T'?j*k+r:r*n+j)];
          const size_t pos=(t*m+i)*n+j;
          dst[pos]=alpha*sum+beta*dst[pos];
        }
  }
};

template<bool Entries>
double check_case(int o,int v,bool cached) {
  const Layout l(o,v,3);
  const int x=o*v,oo=o*o,vv=v*v;
  const size_t minimum=4*l.I*l.P+v*(vv+2*l.P);
  const LadderPlan plan(l,cached ? size_t(-1) : minimum);
  if (!plan.tile) throw std::runtime_error("invalid test plan");
  std::mt19937 rng(11*o+v);
  auto data=[&](size_t n) {
    Vec a(n);
    for (auto& value:a) value=std::uniform_real_distribution<double>(-.25,.25)(rng);
    return a;
  };
  auto symmetric=[&](int n) {
    auto a=data(n*n);
    for (int i=1;i<n;++i)
      for (int j=0;j<i;++j) a[i*n+j]=a[j*n+i];
    return a;
  };
  const auto t=symmetric(x),g=symmetric(x),oooo=symmetric(oo),h=data(oo*oo),ovvv=data(x*vv);
  Vec tau(x*x),panel(x*x),dress(oo*oo),z(oo*x),q(x*x),w(plan.words);
  for (int i=0;i<o;++i) for (int j=0;j<o;++j)
    for (int a=0;a<v;++a) for (int b=0;b<v;++b)
      tau[(i*o+j)*vv+a*v+b]=t[(i*v+a)*x+j*v+b];
  Scalar<Entries> backend{l,plan,w.data()};
  backend.map(l.I*l.P,PackTau{o,v,int(l.P),l.I*l.P,tau.data(),w.data()+(plan.cached?2*l.P*l.P:0)});
  auto result=data(x*x),reference=result;
  paired::hole(backend,oooo.data(),g.data(),h.data(),result.data(),panel.data(),dress.data());
  paired::z(backend,ovvv.data(),z.data(),panel.data(),q.data());
  double worst=0.;
  auto verify=[&](double a,double b) {
    if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("nonfinite result");
    worst=std::max(worst,std::abs(a-b));
  };
  for (int i=0;i<o;++i) for (int j=0;j<o;++j) for (int k=0;k<o;++k) {
    for (int l=0;l<o;++l) {
      double f=oooo[(k*o+i)*oo+l*o+j]+h[(l*o+k)*oo+i*o+j]+h[(k*o+l)*oo+j*o+i];
      for (int c=0;c<v;++c) for (int d=0;d<v;++d)
        f+=g[(k*v+c)*x+l*v+d]*tau[(i*o+j)*vv+c*v+d];
      for (int ab=0;ab<vv;++ab) reference[(i*o+j)*vv+ab]+=f*tau[(k*o+l)*vv+ab];
    }
    for (int a=0;a<v;++a) {
      double f=0.;
      for (int c=0;c<v;++c) for (int d=0;d<v;++d)
        f+=tau[(i*o+j)*vv+d*v+c]*ovvv[(k*v+d)*vv+c*v+a];
      verify(z[((k*o+i)*o+j)*v+a],f);
    }
  }
  for (int i=0;i<x*x;++i) verify(result[i],reference[i]);
  return worst;
}
} // namespace

int main() {
  double error=0.;
  int cases=0;
  for (int o:{4,5,9,13}) for (int v:{4,7,12,23}) for (bool cached:{false,true}) {
    error=std::max({error,check_case<false>(o,v,cached),check_case<true>(o,v,cached)});
    cases+=2;
  }
  std::cout<<"CC_PAIRS_CHECK cases="<<cases<<" max_abs="<<error<<'\n';
  return error>1.e-11;
}
