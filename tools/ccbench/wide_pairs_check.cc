// SPDX-License-Identifier: GPL-3.0-or-later
// c++ -std=c++17 -O2 -I. tools/ccbench/wide_pairs_check.cc -o /tmp/wide_pairs_check
#include <src/cc/wide_pairs.h>
#include <iostream>
#include <random>

namespace {
using namespace bagel::cc;
using wide::PairPlan;
using Vec=std::vector<double>;
void require(bool ok) {
  if (!ok) throw std::runtime_error("Wide particle ladder test failed");
}

struct Backend {
  size_t reverse=0;
  template<class F> void map(size_t n,F f) {
    for (size_t k=0;k<n;++k) f(k);
  }
  void gemm(char ta,char tb,size_t m,size_t n,size_t k,double alpha,
            const double* a,const double* b,double beta,double* c) {
    require(m && n && k && std::max({m,n,k})<=8192 && alpha==1.);
    if (ta=='T') {
      require(tb=='N' && beta==1.);
      ++reverse;
    }
    for (size_t i=0;i<m;++i) for (size_t j=0;j<n;++j) {
      double s=0.;
      for (size_t l=0;l<k;++l)
        s+=(ta=='N' ? a[i*k+l]:a[l*m+i])*(tb=='N' ? b[l*n+j]:b[j*k+l]);
      if (beta) s+=c[i*n+j];
      require(std::isfinite(s));
      c[i*n+j]=s;
    }
  }
};

double check(size_t o,size_t v,size_t q,size_t block,unsigned& paths) {
  const size_t p=pairs(v),h=pairs(o),n=o*o*v*v;
  std::mt19937 rng(1000*o+v);
  std::uniform_real_distribution<double> dist(-.5,.5);
  Vec vv(p*q),tau(n),ref(n);
  for (double& f:vv) f=dist(rng);
  for (double& f:tau) f=dist(rng);
  for (size_t i=0;i<o;++i) for (size_t j=0;j<o;++j)
    for (size_t a=0;a<v;++a) for (size_t b=0;b<v;++b)
      if (i*v+a>j*v+b) tau[((i*o+j)*v+a)*v+b]=tau[((j*o+i)*v+b)*v+a];

  // Reference directly in all ordered orbitals, including i==j and a==b.
  auto factor=[&](size_t a,size_t b,size_t t) {
    return vv[(pairs(std::max(a,b))+std::min(a,b))*q+t];
  };
  for (size_t a=0;a<v;++a) for (size_t b=0;b<v;++b)
    for (size_t c=0;c<v;++c) for (size_t d=0;d<v;++d) {
      double g=0.;
      for (size_t t=0;t<q;++t) g+=factor(a,c,t)*factor(b,d,t);
      for (size_t ij=0;ij<o*o;++ij)
        ref[(ij*v+a)*v+b]+=tau[(ij*v+c)*v+d]*g;
    }
  double worst=0.;
  const double nan=std::numeric_limits<double>::quiet_NaN();
  const size_t base=4*h*p;
  for (size_t budget:{base+v*(2*block+2*h),base+v*(p+2*h),
                      base+v*(p+2*h+2*block),base+block*(p+2*h+2*block)}) {
    const PairPlan plan(o,v,q,budget,block);
    if (!plan.width) {
      require(budget<base+v*(p+2*h+2*block));
      continue;
    }
    require(plan.words<=budget && plan.width>=v && plan.width<=block);
    paths|=1u<<unsigned(plan.borrow);
    for (bool alias:{false,true}) {
      Vec input=tau,out(n,nan),scratch(plan.words,nan);
      double* y=alias ? input.data() : out.data();
      Backend engine;
      wide::pair_ladder(engine,plan,vv.data(),input.data(),y,scratch.data());
      require((engine.reverse>0)==(plan.width<p));
      require(alias || input==tau);
      for (size_t k=0;k<n;++k) {
        const double err=std::abs(y[k]-ref[k]);
        require(std::isfinite(err) && err<2.e-12);
        worst=std::max(worst,err);
      }
    }
  }
  return worst;
}
}

int main() {
  unsigned paths=0;
  double worst=0.;
  for (size_t o:{1,2,5}) for (size_t v:{1,2,7,14,23})
    worst=std::max(worst,check(o,v,7,v+v/2,paths));
  // Cross both the 128-row and the 1024-column rounding boundaries.
  worst=std::max(worst,check(1,51,1,1152,paths));
  require(paths==7);
  const size_t gib=size_t(1)<<27;
  require(!PairPlan(24,610,1408,gib).width && !PairPlan(24,610,8193,8*gib).width);
  for (const auto& l:{PairPlan(24,610,1408,5*gib/2),PairPlan(60,386,2276,8*gib)}) {
    const size_t budget=l.o==24 ? 5*gib/2 : 8*gib;
    require(l.width>=l.v && l.width<=8192 && l.words<=budget);
    std::cout<<"wide_pairs o="<<l.o<<" v="<<l.v<<" q="<<l.q
             <<" width="<<l.width<<" words="<<l.words<<'\n';
  }
  std::cout<<"wide_pairs paths="<<paths<<" max_error="<<worst<<'\n';
}
