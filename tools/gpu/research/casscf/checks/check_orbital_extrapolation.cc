// SPDX-License-Identifier: GPL-3.0-or-later
// Host-only local fixed-point maps with an alternating orbital gauge.
#include <src/casopt/orbital_extrapolation.h>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
struct Vec {
  double x, y;
  std::shared_ptr<Vec> clone() const { return std::make_shared<Vec>(); }
  std::shared_ptr<Vec> copy() const { return std::make_shared<Vec>(*this); }
  double dot_product(const Vec& v) const { return x*v.x + y*v.y; }
  double norm() const { return std::hypot(x,y); }
  void scale(double a) { x*=a; y*=a; }
  void ax_plus_y(double a,const Vec& v) { x+=a*v.x; y+=a*v.y; }
};
using Model = bagel::casopt::OrbitalExtrapolation<Vec>;
struct Test {
  int checked=0, abs_fallback=0;
  static void require(bool condition) {
    if (!condition) throw std::runtime_error("guard or span mismatch");
  }
  void compare(const Vec& v,const Vec& ref) {
    double err = std::hypot(v.x-ref.x,v.y-ref.y);
    double rel = 1.e-12*std::max(v.norm(),ref.norm());
    require(std::isfinite(err) && err <= std::max(1.e-12,rel));
    ++checked;
    abs_fallback += err > rel;
  }
  // A single real mode, two distinct modes and a growing perturbation.
  // Orthogonal phase flips must be transported before fitting the linear response.
  void linear(double a,double b,double y,bool alternate) {
    Model state;
    double model=0.;
    Vec x{1.e-3,y};
    bool accelerated=false;
    for (int i=0;i<3;++i) {
      const double sign = alternate && (i&1) ? -1. : 1.;
      Vec raw{sign*x.x,x.y};
      std::shared_ptr<const Vec> step=raw.copy();
      Vec grad{-raw.x,-raw.y};
      auto gauge=[=](Vec& v){ if (alternate) v.x=-v.x; };
      int span=state.advance(gauge,grad,raw.norm(),1.e-9,-1.,.4,step,model);
      require(span>=1 && step->norm()<.08 && grad.dot_product(*step)<0.);
      if (y==0.) require(std::pow(a,span)>(a<.85 ? .125 : .2));
      if (span>1) {
        require(model<0.);
        accelerated=true;
      }
      Vec ref{};
      for (int j=0;j<span;++j) {
        ref.x += sign*x.x;
        ref.y += x.y;
        x.x *= a;
        x.y *= b;
      }
      compare(*step,ref);
    }
    require(accelerated);
  }
  void guards() {
    Model model;
    auto solve=[&](Vec raw,double energy,double radius,double eps=1.e-10,double sign=-1.) {
      std::shared_ptr<const Vec> step=raw.copy();
      Vec grad{sign*raw.x,sign*raw.y};
      double dm=-1.;
      int n=model.advance([](Vec&){},grad,raw.norm(),eps,energy,radius,step,dm);
      if (n==1 && std::isfinite(raw.norm())) compare(*step,raw);
      return n;
    };
    model.negative_curvature(-1.);
    for (int i=0;i<5;++i) require(solve({.001*std::pow(.8,i),0.},-1.,.4)==1);
    require(solve({.001*std::pow(.8,5),0.},-1.1,.4)>1);
    // Even after leaving a saddle the conservative bound is retained.
    model.reset();
    for (int i=0;i<2;++i) require(solve({.001*std::pow(.65,i),0.},-1.1,.4)==1);
    require(solve({.001*.65*.65,0.},-1.1,.4)==3);
    model.negative_curvature(-1.);
    for (int i=0;i<3;++i) require(solve({.001*std::pow(1.1,i),0.},-1.,.4)>=1);
    require(model.applied>1.);
    model.reset();
    for (int i=0;i<4;++i) require(solve({.1,0.},-2.,.1)==1);
    for (int i=0;i<4;++i) require(solve({.01,0.},-2.,.4,.01)==1);
    for (int i=0;i<4;++i) require(solve({.01,0.},-2.,.4,1.e-10,1.)==1);
    for (int i=0;i<4;++i) require(solve({0.,0.},-2.,.4)==1);
    require(solve({std::numeric_limits<double>::quiet_NaN(),0.},-2.,.4)==1);
  }
};
}

int main() try {
  Test t;
  for (bool alternate : {false,true}) {
    t.linear(.65,.4,0.,alternate);
    t.linear(.88,.3,0.,alternate);
    t.linear(.88,.3,.0002,alternate);
    t.linear(1.1,.3,0.,alternate);
  }
  t.guards();
  std::printf("checked=%d failed=0 abs_fallback=%d\n",t.checked,t.abs_fallback);
} catch (const std::exception& e) {
  std::fprintf(stderr,"failed=1 %s\n",e.what());
  return 1;
}
