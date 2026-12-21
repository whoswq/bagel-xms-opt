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

// The columns of the physical transformation are stored as rows in BAGEL.
Vec transform(int n, const Vec& y, const Vec& a) {
  Vec tmp(n*n), result(n*n);
  for (int j=0;j<n;++j)
    for (int k=0;k<n;++k)
      for (int i=0;i<n;++i)
        tmp[i+n*j]+=y[i+n*k]*a[k+n*j];
  for (int j=0;j<n;++j)
    for (int k=0;k<n;++k)
      for (int i=0;i<n;++i)
        result[i+n*j]+=tmp[i+n*k]*y[j+n*k];
  return result;
}

void solve(int n,int drop,int negative) {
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
  for (int i=0;i+1<n;i+=2) {
    rot[i+n*i]=rot[i+1+n*(i+1)]=.8;
    rot[i+n*(i+1)]=.6;
    rot[i+1+n*i]=-.6;
  }
  s=transform(n,rot,s);
  w=transform(n,rot,w);
  Caspt2Denom device(n,0,true);
  const auto info=device.solve(s.data(),w.data(),1.e-9,e.data(),y.data());
  if (info.rank!=n-drop || info.negative!=negative || device.checked()!=2)
    throw std::runtime_error("retained interval");
  compare(e,target);
  compare(transform(n,y,s),identity);
  compare(transform(n,y,w),spectrum);
  // A metric null direction alone would not detect nonzero padding.
  for (int i=negative;i<negative+drop;++i)
    for (int j=0;j<n;++j)
      if (y[i+n*j]!=0.) throw std::runtime_error("null row");
}
} // namespace

int main() {
  solve(31,0,0);
  solve(32,3,29);
  solve(65,7,11);
  solve(219,37,88);
  constexpr int n=32;
  constexpr double cut=1.e-9;
  Caspt2Denom device(n,0,false);
  Vec s(n*n),w(n*n),y(n*n,-1.),e(n,-1.);
  for (int i=0;i<n;++i) s[i+i*n]=w[i+i*n]=1.;
  for (double value:{std::nextafter(cut,0.),cut,std::nextafter(cut,1.)}) {
    s[0]=value;
    const auto info=device.solve(s.data(),w.data(),cut,e.data(),y.data());
    if (info.rank || y!=Vec(n*n,-1.) || e!=Vec(n,-1.)) throw std::runtime_error("threshold");
    ++rejected;
  }
  try {
    Caspt2Denom small(n,1,false);
    throw std::logic_error("accepted tiny budget");
  } catch (const std::runtime_error& err) {
    if (std::string(err.what())!="budget") throw;
    ++rejected;
  }
  std::cout<<"checked="<<checked<<" failed="<<failed<<" abs_fallback="<<absolute
           <<" max_abs="<<worst<<" rejected="<<rejected<<'\n';
  return failed || checked!=12 || rejected!=4;
}
