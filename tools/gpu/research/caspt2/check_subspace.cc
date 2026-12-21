// SPDX-License-Identifier: GPL-3.0-or-later
// Exercise the device implementation independently of the SMITH tensor layout.
#include <src/smith/caspt2/cuda/subspace.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using Vector = std::vector<double>;
using bagel::gpu::Caspt2Space;

namespace {
int checked=0, failed=0, fallback=0;
double max_error=0., max_relative=0.;

void compare(const Vector& a, const Vector& b) {
  if (a.size()!=b.size()) throw std::logic_error("invalid size");
  double aa=0., bb=0., dd=0.;
  for (size_t i=0; i<a.size(); ++i) {
    aa+=a[i]*a[i];
    bb+=b[i]*b[i];
    dd+=(a[i]-b[i])*(a[i]-b[i]);
  }
  const double err=std::sqrt(dd), scale=std::sqrt(std::max(aa,bb));
  ++checked;
  if (!std::isfinite(aa+bb+dd) || err>1.e-12*std::max(1.,scale)) ++failed;
  else if (err>1.e-12*scale) ++fallback;
  max_error=std::max(max_error,err);
  if (scale) max_relative=std::max(max_relative,err/scale);
}

double dot(const Vector& x,const Vector& y) {
  long double sum=0.;
  for (size_t i=0; i<x.size(); ++i) sum+=static_cast<long double>(x[i])*y[i];
  return sum;
}

void test(size_t n,int cap) {
  Caspt2Space gpu(n,cap,0);
  auto reject=[](const char* reason, auto op) {
    try { op(); }
    catch (const std::runtime_error& e) {
      if (std::string(e.what())==reason) return;
      throw;
    }
    throw std::runtime_error("invalid operation accepted");
  };
  reject("basis_order",[&]{gpu.project(2);});
  reject("empty_basis",[&]{gpu.combine(nullptr,0.);});
  reject("out_of_bounds",[&]{gpu.init(n,1,nullptr,nullptr);});
  reject("out_of_bounds",[&]{gpu.append(n-1,2,nullptr,nullptr);});
  reject("out_of_bounds",[&]{gpu.read(n+1,0,nullptr,nullptr,nullptr);});
  std::mt19937 rng(2004);
  std::uniform_real_distribution<double> random(-1.,1.);
  auto values=[&] {
    Vector x(n);
    for (double& t : x) t=random(rng);
    return x;
  };
  auto g=values(), d=values();
  const size_t split=n/3;
  gpu.init(0,split,g.data(),d.data());
  gpu.init(split,n-split,g.data()+split,d.data()+split);
  std::vector<Vector> c,s;
  for (int iter=0; iter<2*cap+1; ++iter) {
    if (int(c.size())==cap) {
      c.erase(c.begin()+1);
      s.erase(s.begin()+1);
    }
    c.push_back(values());
    s.push_back(values());
    gpu.append(0,split,c.back().data(),s.back().data());
    gpu.append(split,n-split,c.back().data()+split,s.back().data()+split);
    Vector products, weights;
    for (size_t j=0; j<c.size(); ++j) {
      products.push_back(dot(c[j],c.back()));
      products.push_back(dot(s[j],s.back()));
      weights.push_back(random(rng)/std::sqrt(double(c.size())));
    }
    products.push_back(dot(g,s.back()));
    compare(products,gpu.project(c.size()));
    Vector x(n), y(n), next(n), r(n), a(n);
    const auto norms=gpu.combine(weights.data(),0.04);
    gpu.read(0,n,x.data(),y.data(),next.data());
    for (size_t i=0; i<n; ++i) {
      double ci=0., si=0.;
      for (size_t j=0; j<c.size(); ++j) {
        ci+=weights[j]*c[j][i];
        si+=weights[j]*s[j][i];
      }
      c[0][i]=ci;
      s[0][i]=si;
      r[i]=g[i]+si;
      a[i]=-r[i]/(d[i]*d[i]+0.04);
    }
    compare(x,c.front());
    compare(y,s.front());
    compare(next,a);
    compare(norms,{std::sqrt(dot(r,r)),std::sqrt(dot(a,a))});
  }
  g[0]=std::numeric_limits<double>::infinity();
  gpu.append(0,n,g.data(),d.data());
  reject("nonfinite",[&]{gpu.project(cap);});
}
} // namespace

int main() {
  test(31,3);
  test(2051,10);
  test(1048593,5);
  try { Caspt2Space space(100,3,1); ++failed; }
  catch (const std::runtime_error& e) { if (std::string(e.what())!="budget") throw; }
  std::cout << "checked=" << checked << " failed=" << failed << " abs_fallback=" << fallback
            << " max_abs=" << max_error << " max_relative=" << max_relative << std::endl;
  return failed!=0;
}
