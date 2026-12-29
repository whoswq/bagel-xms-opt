// SPDX-License-Identifier: GPL-3.0-or-later
// c++ -std=c++17 -O2 -fopenmp -I. -I"$BUILD_DIR" tools/ccbench/wide_sigma_check.cc -lblas
#include <src/cc/wide_sigma.h>
#include <src/cc/eom.h>
#include <src/cc/host.h>
#include <iostream>
#include <random>
#include <utility>

namespace {
using namespace bagel::cc;
using Vec=std::vector<double>;

// Test both the delegated ladder and the local panel implementation.
struct Engine : wide::Engine {
  Host* host=nullptr;
  size_t ladders=0;
  bool ladder(const wide::Data& d,const double* tau,double* dst) override {
    ++ladders;
    if (!host) return false;
    // A device implementation can use the output for transient data.
    std::fill_n(dst,d.o*d.o*d.v*d.v,std::numeric_limits<double>::quiet_NaN());
    host->ladder(dst,tau);
    return true;
  }
};

double check(size_t o,size_t v) {
  const Layout l(o,v,7);
  std::mt19937 rng(17*o+v);
  auto data=[&](size_t n) {
    Vec a(n);
    for (auto& value:a) value=std::uniform_real_distribution<double>(-.1,.1)(rng);
    return a;
  };
  auto symmetric=[&](size_t n) {
    Vec a=data(n*n*l.q);
    for (size_t i=1;i<n;++i) for (size_t j=0;j<i;++j)
      std::copy_n(a.data()+(i*n+j)*l.q,l.q,a.data()+(j*n+i)*l.q);
    return a;
  };
  auto vec=[&]() {
    Vec a=data(l.n);
    for (size_t i=0;i<o;++i) for (size_t j=0;j<o;++j)
      for (size_t b=0;b<v;++b) for (size_t c=0;c<v;++c)
        if (i*v+b>j*v+c) a[l.x+((i*o+j)*v+b)*v+c]=a[l.x+((j*o+i)*v+c)*v+b];
    return a;
  };
  const Vec oo=symmetric(o),ov=data(l.x*l.q),vv=symmetric(v);
  auto g=data(l.count);
  auto gram=[&](size_t offset,const Vec& a,const Vec& b) {
    const size_t m=a.size()/l.q,n=b.size()/l.q;
    dgemm_("T","N",n,m,l.q,1.,b.data(),l.q,a.data(),l.q,0.,g.data()+offset,n);
  };
  std::copy(vv.begin(),vv.end(),g.begin()+l.vv);
  gram(l.oooo,oo,oo); gram(l.ovoo,ov,oo); gram(l.ovov,ov,ov);
  gram(l.oovv,oo,vv); gram(l.ovvv,ov,vv);
  const double* a=g.data();
  wide::Data d{o,v,l.q,1,a,a+l.oooo,a+l.ovoo,a+l.ovov,a+l.oovv,a+l.fov,a+l.foo,a+l.fvv,
               oo.data(),ov.data(),vv.data()};
  const LadderPlan plan(l,size_t(-1));
  Vec ladder(plan.words),cache(eom_sigma_size(o,v)),diag(l.x),other(l.x),s(l.n),y(l.n);
  Host B{l,a,plan,ladder.data()};
  Engine e;
  const Vec t=vec();
  prepare_ladder(B,l,a+l.vv,B.work);
  eom_prepare(B,l,a,t.data(),cache.data(),diag.data());
  double worst=0;
  auto compare=[&](const Vec& x,const Vec& y) {
    for (size_t i=0;i<x.size();++i) {
      const double err=std::abs(x[i]-y[i]);
      if (!std::isfinite(err)) throw std::runtime_error("Nonfinite wide sigma");
      worst=std::max(worst,err);
    }
  };
  const size_t words=wide::wide_sigma_size(o,v),tail=wide::wide_sigma_tail(o,v);
  if (tail>=words || words>=eom_sigma_size(o,v)+v*v)
    throw std::runtime_error("Invalid compact EOM workspace");
  const double poison=std::numeric_limits<double>::quiet_NaN();
  for (bool compress:{false,true}) for (size_t tile:{1,3,8}) {
    d.tile=tile;
    Vec work(words,poison);
    Vec stripe(wide::residual_extra(d)),scratch(residual_size(o,v));
    double* panel=tile==1 ? nullptr:stripe.data();
    e.host=tile==3 ? &B:nullptr;
    // The same mixed product is used for the ground-state residual.
    residual(B,o,v,t.data(),t.data()+l.x,d.oooo,d.ovoo,d.ovov,d.oovv,a+l.ovvv,
             d.fov,d.foo,d.fvv,s.data(),s.data()+l.x,scratch.data());
    wide::residual_wide(e,d,t.data(),y.data(),scratch.data());
    compare(s,y);
    const auto raw=d.oovv;
    Vec integrals(pairs(o)*pairs(v),poison);
    if (compress) {
      d.oovv_packed=true;
      // Include the fallback when T is too small, short rows in both
      // pair axes, and a panel that holds the whole lower triangle.
      Vec buf(tile==1 ? 0 : tile==3 ? (o+v+1)*l.q : (pairs(o)+pairs(v))*l.q);
      wide::form_oovv(e,d,integrals.data(),buf.data(),buf.size());
      d.oovv=integrals.data();
      for (size_t k=0;k<o;++k) for (size_t i=0;i<o;++i)
        for (size_t a=0;a<v;++a) for (size_t c=0;c<v;++c)
          if (!(std::abs(wide::oovv_value(d,k,i,a,c)-raw[((k*o+i)*v+a)*v+c])<1.e-13))
            throw std::runtime_error("Invalid packed (ki|ac)");
    }
    wide::wide_prepare(e,d,t.data(),work.data(),other.data(),panel);
    compare(diag,other);
    const Vec saved(work.begin(),work.end()-tail);
    for (int test=0;test<3;++test) {
      Vec packed=data(l.x+pairs(l.x)),r(l.n,poison);
      if (!test) std::fill(packed.begin()+l.x,packed.end(),0.);
      if (test==1) std::fill(packed.begin(),packed.begin()+l.x,0.);
      const eom::Expand expand{int(o),int(v),int(l.x),packed.data(),r.data()};
      for (size_t k=0;k<packed.size();++k) expand(k);
      eom_sigma(B,l,a,t.data(),r.data(),s.data(),cache.data());
      auto apply=[&](const Vec& input,bool seed,bool compact) {
        // Davidson can reuse the entire scratch tail between applications.
        std::fill(work.end()-tail,work.end(),poison);
        std::fill(y.begin(),y.end(),poison);
        std::fill(stripe.begin(),stripe.end(),poison);
        e.ladders=0;
        wide::wide_sigma(e,d,t.data(),input.data(),y.data(),work.data(),panel,seed,compact);
        if (e.ladders!=size_t(!seed || !wide::sigma_detail::seed_df(d)))
          throw std::runtime_error("Wrong EOM seed ladder route");
        if (!std::equal(saved.begin(),saved.end(),work.begin()))
          throw std::runtime_error("EOM action modified the fixed workspace");
        compare(s,y);
      };
      // Exercise the optimized path before a full action can populate
      // any scratch, with no allocated R2 component.
      if (!test) {
        const Vec guess(r.begin(),r.begin()+l.x);
        apply(guess,true,true);
        apply(guess,true,false);
      }
      apply(packed,false,true);
      apply(r,false,false);
    }
    d.oovv=raw;
    d.oovv_packed=false;
  }
  std::cout<<"EOM_WIDE_CHECK o="<<o<<" v="<<v<<" work="<<words<<" tail="<<tail
           <<" seed_df="<<wide::sigma_detail::seed_df(d)<<" max_abs="<<worst<<std::endl;
  return worst;
}
}

int main() {
  // Check the high offsets without allocating a molecular workspace.
  const size_t o=64,v=512,n=o*o*v*v;
  const size_t words=wide::wide_sigma_size(o,v),tail=wide::wide_sigma_tail(o,v);
  if (words>=6*n || tail<3*n || words-tail<2*n)
    throw std::runtime_error("Wide EOM workspace or scratch offset out of bounds");
  double worst=0.;
  for (auto [occ,vir]:{std::pair{1,1},{1,7},{3,1},{3,6},{6,5},{5,17},{2,39},{7,37},{16,32}})
    worst=std::max(worst,check(occ,vir));
  return worst>1.e-11;
}
