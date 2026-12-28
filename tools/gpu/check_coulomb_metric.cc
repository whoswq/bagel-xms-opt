// SPDX-License-Identifier: GPL-3.0-or-later
// Link against libbagel. No CUDA toolkit or device is needed.
#include <src/global.h>
#include <src/df/coulomb_metric.h>
#include <src/util/input/input.h>
#include <src/util/math/matrix.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace bagel;

namespace {
constexpr double cutoff = 1.e-8;
constexpr size_t budget = 1u << 20;

void check(bool condition) {
  if (!condition) throw std::runtime_error("Coulomb inverse check failed");
}

Matrix diagonal(double first) {
  Matrix m(3,3,true);
  m.zero();
  m(0,0)=first;
  m(1,1)=4.;
  m(2,2)=1024.;
  return m;
}

void fallback(double first, size_t bytes, const char* reason) {
  auto actual=diagonal(first), expected=diagonal(first);
  const bool full=expected.inverse_half(cutoff);
  const auto result=chol_svd_inverse(actual,cutoff,bytes);
  check(result.full_rank==full && result.fallback && std::string(result.fallback)==reason);
  check(std::equal(actual.data(),actual.data()+actual.size(),expected.data()));
}
}

int main() try {
  static_variables();
  PTree input;
  check(!request_chol_svd(input));
  input.put("df_metric","standard");
  check(!request_chol_svd(input));
  input.put("df_metric","chol_svd");
  check(request_chol_svd(input));
  input.put("df_metric","unknown");
  bool rejected=false;
  try { request_chol_svd(input); }
  catch (const std::invalid_argument&) { rejected=true; }
  check(rejected);

  auto a=diagonal(1.e-6);
  auto result=chol_svd_inverse(a,cutoff,budget);
  check(result.full_rank && !result.fallback);
  check(std::abs(a(0,0)-1000.)<1.e-10 && std::abs(a(1,1)-.5)<1.e-14 && std::abs(a(2,2)-.03125)<1.e-14);
  Matrix b(2,2,true);
  b(0,0)=b(1,1)=2.5;
  b(0,1)=b(1,0)=1.5;
  result=chol_svd_inverse(b,cutoff,budget);
  check(result.full_rank && !result.fallback);
  for (int i=0;i<2;++i)
    for (int j=0;j<2;++j) check(std::abs(b(i,j)-(i==j ? .75 : -.25))<1.e-13);

  fallback(0.,budget,"rank_deficient");
  fallback(std::nextafter(cutoff,0.),budget,"rank_deficient");
  // A direction at the cutoff is zeroed by the standard inverse. It must
  // also trigger the rank-deficient projector, including on budget fallback.
  auto boundary=diagonal(cutoff);
  check(!boundary.inverse_half(cutoff) && boundary(0,0)==0.);
  fallback(cutoff,budget,"rank_deficient");
  fallback(cutoff,1,"budget");
  check(diagonal(cutoff).tildex(cutoff)->mdim()==2);
  fallback(std::nextafter(cutoff,1.),budget,"cutoff");
  fallback(1.,1,"budget");
  std::cout << "Coulomb inverse, projector, cutoff and budget checks passed" << std::endl;
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
