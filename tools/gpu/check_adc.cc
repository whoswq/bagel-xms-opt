// SPDX-License-Identifier: GPL-3.0-or-later
// Check the same action at identical orbitals, trial vector and energy.
#include <src/adc/host.h>
#include <random>
#include <string>
using namespace bagel::adc;

namespace {
void require(bool ok,const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void close(double a,double b) {
  require(std::isfinite(a+b) && std::abs(a-b)<=1.e-11*std::max({1.,std::abs(a),std::abs(b)}),
          "ADC(2) fixed-action mismatch");
}
// Exercise the production two-column layout with independent scalar BLAS
// and an out-of-place reference for the two folded products.
struct BlockHost : Host {
  static constexpr bool has_block=true;
  bool stack=true;
  bool block() const { return true; }
  bool bundle_vv() const { return stack; }
  void four(bool trans,size_t m,size_t n,size_t stride,const double* t,const double* a,
            const double* b,double* c,double* d,bool add) {
    for (size_t i:{size_t(0),stride}) {
      mm(trans ? 'T':'N','N',m,1,n,1.,t,a+i,add,c+i);
      mm(trans ? 'T':'N','N',m,1,n,1.,t,b+i,add,d+i);
    }
  }
  void fold_pair(size_t o,size_t v,size_t q,size_t,const double* gap,const double* ov,
                 double* w,double*,double*,double w0,double w1,double& n0,double& n1) {
    const size_t x=o*v;
    Vector raw(x*x),p(x*x);
    for (int i=0;i<2;++i) {
      auto f=w+i*x*q;
      mm('N','T',x,x,q,1.,f,ov,0.,raw.data());
      (i ? n1:n0)=fold(x*x,Fold{v,x,x,0,gap,raw.data(),p.data(),i ? w1:w0,true},x);
      mm('N','N',x,q,x,1.,p.data(),ov,0.,f);
    }
  }
};
struct Diagonal : Operator {
  double diag=0.5;
  Vector guess(const std::vector<int>& ix) override {
    Vector m(ix.size()*ix.size());
    for (size_t i=0;i<ix.size();++i) m[i*(ix.size()+1)]=diag;
    return m;
  }
  double apply(const double* x,double,double* y,bool) override {
    for (int i=0;i<4;++i) y[i]=diag*x[i];
    return 0.;
  }
};
// An exact Ritz vector on the first accelerated refresh must still
// trigger a separate native action at each unmodified root energy.
struct Refresh : Diagonal {
  bool provisional=false;
  int starts=0,checks=0;
  bool refine(bool active) override {
    starts+=active;
    provisional=active;
    return active;
  }
  double apply(const double* x,double w,double* y,bool exact) override {
    if (exact && !provisional) {
      close(w,diag);
      ++checks;
    }
    return Diagonal::apply(x,w,y,exact);
  }
};
struct PairProbe : Diagonal {
  bool enabled=true,corrupt=false;
  int pairs=0;
  Vector shifts;
  bool block() const override { return enabled; }
  double apply(const double* x,double w,double* y,bool exact) override {
    if (!exact) shifts.push_back(w);
    for (int i=0;i<5;++i) y[i]=diag*x[i];
    return 0.;
  }
  void apply2(const double* x,double w,double* y,double& d,
              const double* u,double z,double* v,double& e) override {
    require(std::abs(w-z)>=1.e-5,"ADC(2) pair has coincident interpolation points");
    ++pairs;
    Operator::apply2(x,w,y,d,u,z,v,e);
    if (corrupt) e=-1.;
  }
};
void pairs(Input s) {
  // Five equal CIS seeds produce two pairs and one unpaired tail.
  s.gap.assign(5,.5);
  s.fast=true;
  PairProbe batch,single,native;
  single.enabled=false;
  Result a,b,c;
  davidson(s,batch,a);
  davidson(s,single,b);
  require(batch.pairs==2 && !single.pairs && batch.shifts.size()==5 &&
          batch.shifts==single.shifts && a.matvecs==b.matvecs && a.iterations==b.iterations,
          "ADC(2) paired search changed shift order or omitted the tail");
  for (int k=0;k<s.roots;++k) {
    close(a.roots[k].omega,b.roots[k].omega);
    close(a.roots[k].singles,b.roots[k].singles);
  }
  s.fast=false;
  davidson(s,native,c);
  require(!native.pairs && native.shifts.empty(),"Native ADC(2) action was paired");
  batch.corrupt=true;
  s.fast=true;
  Result invalid;
  try { davidson(s,batch,invalid); }
  catch (const SearchBreakdown&) { return; }
  throw std::runtime_error("Accepted invalid second ADC(2) norm");
}
void roots() {
  Diagonal op;
  Input s{};
  s.gap.assign(4,.5);
  s.roots=2;
  s.tol=1.e-8;
  s.limit=80;
  s.space=32;
  Result r;
  davidson(s,op,r);
  require(r.roots.size()==2,"Missing degenerate ADC(2) root");
  close(r.roots[0].omega,.5);
  close(r.roots[1].omega,.5);
  close(Host{}.dot(4,r.roots[0].x.data(),r.roots[1].x.data()),0.);
  Refresh mixed;
  Input fast=s;
  fast.fast=true;
  Result certified;
  davidson(fast,mixed,certified);
  require(mixed.starts==1 && !mixed.provisional && mixed.checks==fast.roots &&
          certified.roots.size()==r.roots.size(),"Missing native ADC(2) verification");
  pairs(s);
  auto reject=[&](const std::string& message) {
    Result out;
    try { davidson(s,op,out); }
    catch (const std::runtime_error& e) {
      require(std::string(e.what()).find(message)!=std::string::npos && out.roots.empty(),
              "Unexpected ADC(2) failure");
      return;
    }
    throw std::runtime_error("ADC(2) accepted an invalid result");
  };
  op.diag=1.1;
  reject("pole");
  op.diag=.5;
  s.limit=1;
  reject("did not converge");
}
}

void check_pairing() {
  Input s{};
  s.fast=true;
  s.roots=2;
  s.o=16; s.v=64; s.q=320;
  Plan plan;
  plan.tile=s.o;
  const size_t scratch=sizeof(float)*s.o*s.v*s.q;
  require(pairing(s,plan,scratch,false)==PairMode::dense,"Missing dense pair");
  require(pairing(s,plan,scratch,true)==PairMode::amplitudes,"Cached vv should share T only");
  plan.tile=3;
  require(pairing(s,plan,scratch,false)==PairMode::factors,"Missing tiled pair");
  require(pairing(s,plan,scratch-1,false)==PairMode::single,"Pair exceeds scratch");
  plan.tile=2;
  require(pairing(s,plan,scratch,false)==PairMode::single,"Pair exceeds panel");
  plan.tile=s.o;
  plan.spill=1;
  require(pairing(s,plan,scratch,false)==PairMode::single,"Pair with host spill");
  plan.spill=0;
  s.fast=false;
  require(pairing(s,plan,scratch,false)==PairMode::single,"Paired native action");
  s.fast=true;
  s.roots=1;
  require(pairing(s,plan,scratch,false)==PairMode::single,"Paired single root");
}

int main() {
  check_pairing();
  constexpr size_t o=11,v=5,q=7,x=o*v;
  Input s{};
  s.o=o; s.v=v; s.q=q;
  for (size_t i=0;i<o;++i) for (size_t a=0;a<v;++a)
    s.gap.push_back(.4+.01*i+.02*a);
  Host host;
  Plan dense;
  require(dense.fit(s,1000000,0) && dense.tile==o,"No dense ADC layout");
  const size_t base=dense.factors+dense.work-3*x*x;
  auto plan=[&](size_t extra) {
    Plan l;
    require(l.fit(s,base+extra,x*x) && l.factors+l.work<=base+extra,"Bad ADC memory estimate");
    return l;
  };
  const Plan tiled=plan(x*x+8*x*v);
  const Plan packed=plan((x*x+(2*o-1)*v*v)/2+4*x*v);
  const Plan spill=plan(6*x*v);
  require(tiled.tile==4 && !tiled.packed && !tiled.spill,"Missing rectangular panels");
  require(packed.tile==2 && packed.packed && !packed.spill,"Missing symmetric tiles");
  require(spill.tile==2 && spill.spill==x*x,"Missing host spill");
  Plan reject;
  require(!reject.fit(s,base+6*x*v,x*x-1),"Exceeded host spill budget");
  require(!reject.fit(s,base+3*x*v-1,x*x),"Exceeded device panel budget");
  std::mt19937 gen(104);
  std::normal_distribution<double> rand(0.,.04);
  Vector df(dense.factors),u(x),w(x),ref(x),y(x);
  for (auto vec:{&df,&u,&w}) for (auto& a:*vec) a=rand(gen);
  host.each(o*o*q,[&](size_t p) {
    const size_t i=p/q/o,j=p/q%o;
    if (i<j) df[p]=df[(j*o+i)*q+p%q];
  });
  auto vv=df.data()+(o*o+x)*q;
  for (size_t a=0;a<v;++a) for (size_t b=0;b<a;++b)
    std::copy_n(vv+(a*v+b)*q,q,vv+(b*v+a)*q);
  double corr=0,norm=0;
  for (const auto& l:{dense,tiled,packed,spill}) {
    Vector work(l.work+1);
    work.back()=31.;
    Action<Host> op(host,s,l,df.data(),work.data());
    const double energy=op.prepare();
    const double omega=.21;
    auto apply=[&](const Vector& a,double shift) {
      return op.apply(a.data(),shift,y.data(),true);
    };
    const double d2=apply(u,omega);
    require(d2>0.,"Missing ADC(2) doubles");
    if (l.tile==o) {
      ref=y; corr=energy; norm=d2;
    }
    close(corr,energy);
    close(norm,d2);
    for (size_t i=0;i<x;++i) close(ref[i],y[i]);
    apply(w,omega);
    close(host.dot(x,u.data(),y.data()),host.dot(x,w.data(),ref.data()));
    // -d/dw <u|M(w)|u> is the squared doubles norm.
    auto value=[&](double h) {
      apply(u,omega+h);
      return host.dot(x,u.data(),y.data());
    };
    const double h=1.e-3;
    const double f1=value(h),f2=value(2*h),b1=value(-h),b2=value(-2*h);
    close(norm,(f2-8*f1+8*b1-b2)/(12*h));
    require(work.back()==31.,"ADC(2) workspace overflow");
    if (!l.spill) {
      BlockHost eng;
      Vector pair_work(l.work+1),first(x),second(x);
      pair_work.back()=37.;
      Action<BlockHost> batch(eng,s,l,df.data(),pair_work.data());
      close(batch.prepare(),corr);
      const double target=apply(w,.32);
      for (bool stack:{false,true}) {
        eng.stack=stack;
        double n0,n1;
        batch.apply2(u.data(),omega,first.data(),n0,w.data(),.32,second.data(),n1);
        close(n0,norm);
        close(n1,target);
        for (size_t i=0;i<x;++i) {
          close(first[i],ref[i]);
          close(second[i],y[i]);
        }
        require(pair_work.back()==37.,"ADC(2) pair workspace overflow");
      }
    }
  }
  roots();
  std::cout<<"ADC(2) panels, symmetry, norm derivative, paired search, degenerate roots and rejection checks passed\n";
}
