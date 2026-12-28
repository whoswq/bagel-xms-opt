// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone cuSOLVER test. Check the returned basis, including the
// discarded rows, independently of the two eigensolver reconstructions.
#include <src/smith/caspt2/cuda/denominator.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>

namespace {
using Vec=std::vector<double>;
using bagel::gpu::Caspt2Denom;
using Form=Caspt2Denom::Form;
int checked=0, failed=0, absolute=0, rejected=0;
double worst=0.;
void compare(const Vec& a, const Vec& b) {
  double aa=0.,bb=0.,dd=0.;
  for (size_t k=0;k<a.size();++k) {
    aa+=a[k]*a[k]; bb+=b[k]*b[k]; dd+=(a[k]-b[k])*(a[k]-b[k]);
  }
  ++checked;
  const double err=std::sqrt(dd), scale=std::sqrt(std::max(aa,bb));
  worst=std::max(worst,err);
  if (!std::isfinite(aa+bb+dd) || err>1.e-12*std::max(1.,scale)) ++failed;
  else if (err>1.e-12*scale) ++absolute;
}

Vec product(int n, const Vec& y, const Vec& a) {
  Vec tmp(n*n);
  for (int j=0;j<n;++j)
    for (int k=0;k<n;++k)
      for (int i=0;i<n;++i)
        tmp[i+n*j]+=y[i+n*k]*a[k+n*j];
  return tmp;
}

// The columns of the physical transformation are stored as rows in BAGEL.
Vec transform(int n, const Vec& y, const Vec& a) {
  Vec tmp=product(n,y,a), result(n*n);
  for (int j=0;j<n;++j)
    for (int k=0;k<n;++k)
      for (int i=0;i<n;++i)
        result[i+n*j]+=tmp[i+n*k]*y[j+n*k];
  return result;
}

void solve(int n,int drop,int negative,Form form=Form::Reduced) {
  Vec s(n*n),w(n*n),rot(n*n),target(n),identity(n*n),spectrum(n*n),y(n*n,1.),e(n,1.);
  for (int i=0;i<n;++i) {
    s[i+n*i]=i<drop ? 0. : .5+double(i)/n;
    rot[i+n*i]=1.;
    if (i<drop) continue;
    const int row=i-drop<negative ? i-drop : i;
    const double value=double(i-drop-negative)+.5;
    identity[row+n*row]=1.;
    target[row]=spectrum[row+n*row]=value;
    w[i+n*i]=value*s[i+n*i];
  }
  // Rotate neighboring directions, including a retained/discarded pair.
  const bool asymmetric=form==Form::Coupled && !drop;
  for (int i=0;!asymmetric && i+1<n;i+=2) {
    rot[i+n*i]=rot[i+1+n*(i+1)]=.8;
    rot[i+n*(i+1)]=.6;
    rot[i+1+n*i]=-.6;
  }
  s=transform(n,rot,s);
  w=transform(n,rot,w);
  // With diagonal S, the upper triangle of W does not enter the
  // coupled host eigensolver. Averaging W with W^T would fail here.
  Vec input=w, z(n*n);
  if (asymmetric) input[2*n]=3.;
  Caspt2Denom device(n,0,true);
  const auto info=device.solve(s.data(),input.data(),1.e-9,e.data(),y.data(),form,
                               form==Form::Coupled ? z.data() : nullptr);
  if (info.rank!=n-drop || info.negative<negative ||
      info.negative>negative+(form==Form::Coupled ? drop : 0) || device.checked()!=2)
    throw std::runtime_error("retained interval");
  compare(e,target);
  compare(transform(n,y,s),identity);
  compare(transform(n,y,w),spectrum);
  if (form==Form::Coupled) {
    compare(z,product(n,y,s));
    return;
  }
  // A metric null direction alone would not detect nonzero padding.
  for (int i=negative;i<negative+drop;++i)
    for (int j=0;j<n;++j)
      if (y[i+n*j]!=0.) throw std::runtime_error("null row");
}

void bracket() {
  // The shifted 2x2 block has zero diagonal before the small bracketing
  // shift and must be factored with a two-column Bunch-Kaufman pivot.
  constexpr int n=128;
  constexpr double cut=.5;
  Caspt2Denom device(n,0,true);
  Vec s(n*n),z(n*n),e(n),y(n*n);
  for (int i=0;i<n;++i) s[i+i*n]=1.;
  s[1+n]=s[2+2*n]=cut;
  s[2+n]=s[1+2*n]=.25;
  const size_t bytes=device.bytes();
  for (double side:{-1.,1.}) {
    s[0]=cut+side*5.e-14;
    const auto info=device.solve(s.data(),s.data(),cut,e.data(),y.data(),Form::Coupled,z.data());
    const auto b=device.boundary();
    const int rank=n-1-int(side<0.);
    if (info.rank!=rank || b.expected!=rank || b.above!=rank || b.below!=rank ||
        b.candidates!=1 || !(0.<b.radius && b.radius<b.distance) || device.bytes()!=bytes)
      throw std::runtime_error("bracketed rank");
    compare(z,product(n,y,s));
  }
  // The exact equality must be rejected without any inertia override.
  s[0]=cut;
  const Vec y0=y,z0=z,e0=e;
  if (device.solve(s.data(),s.data(),cut,e.data(),y.data(),Form::Coupled,z.data()).rank ||
      device.boundary().radius || y0!=y || z0!=z || e0!=e)
    throw std::runtime_error("ambiguous rank changed output");
  ++rejected;
}
} // namespace

int main() {
  solve(31,0,0);
  solve(32,3,29);
  solve(65,7,11);
  solve(219,37,88);
  solve(37,6,11,Form::Coupled);
  solve(41,0,22,Form::Coupled);
  constexpr int n=32;
  constexpr double cut=1.e-9;
  Caspt2Denom device(n,0,false);
  Vec s(n*n),w(n*n),y(n*n,-1.),e(n,-1.),z(n*n,-1.);
  for (int i=0;i<n;++i) s[i+i*n]=w[i+i*n]=1.;
  for (double value:{std::nextafter(cut,0.),cut,std::nextafter(cut,1.)}) {
    s[0]=value;
    for (Form form:{Form::Reduced,Form::Coupled}) {
      const auto info=device.solve(s.data(),w.data(),cut,e.data(),y.data(),form,
                                   form==Form::Coupled ? z.data() : nullptr);
      if (info.rank || y!=Vec(n*n,-1.) || e!=Vec(n,-1.) || z!=Vec(n*n,-1.))
        throw std::runtime_error("threshold");
      ++rejected;
    }
  }
  for (double side:{-1.,1.}) {
    s[0]=cut+side*5.e-14;
    w[0]=.25*s[0];
    const auto info=device.solve(s.data(),w.data(),cut,e.data(),y.data(),Form::Coupled,z.data());
    if (info.rank!=n-int(side<0.) || std::abs(e[0]-(side>0. ? .25 : 0.))>1.e-12)
      throw std::runtime_error("resolved rank boundary");
    compare(z,product(n,y,s));
  }
  if (device.boundary_checks()!=5 || device.boundary_accepted()!=2)
    throw std::runtime_error("boundary accounting");
  bracket();
  try {
    Caspt2Denom small(n,1,false);
    throw std::logic_error("accepted tiny budget");
  } catch (const std::runtime_error& err) {
    if (std::string(err.what())!="budget") throw;
    ++rejected;
  }
  std::cout<<"checked="<<checked<<" failed="<<failed<<" abs_fallback="<<absolute
           <<" max_abs="<<worst<<" rejected="<<rejected<<'\n';
  return failed || checked!=24 || rejected!=8;
}
