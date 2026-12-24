// SPDX-License-Identifier: GPL-3.0-or-later
// Build with the configured host compiler, -I. -I"$BUILD_DIR" and BLAS.
// For OpenMP builds link libbagel as well. No CUDA device is required.
#include <src/ci/fci/native_csf/csf_ci_kernel.h>
#include <array>
#include <iostream>
#include <random>
#include <string>

namespace {
using std::size_t;
using Values = std::vector<double>;

struct Fock {
  size_t n;
  bool sparse;
  double element(size_t q, size_t s) const {
    if (sparse && q != s) return 0.;
    return 1. + q - 2. * s;
  }
};

// Small exact integers make the result independent of the summation tree.
// Use full triples and a direct sort as the reference for the compact plan.
void check_fold(size_t n, bool sparse) {
  const size_t p = n*n;
  const Fock f{n, sparse};
  Values d1(p), d2(p*p), d3(p*p*p), d4(p*p*p), expected(p*p*p), two(p*p);
  Values commutator(p*p), corrected(p*p);
  std::mt19937 rng(n);
  auto index = [p](size_t a, size_t b, size_t c) {
    std::array<size_t,3> t{a,b,c};
    std::sort(t.begin(), t.end());
    return t[0]+p*(t[1]+p*t[2]);
  };
  auto pair = [p](size_t x, size_t y) {
    return std::min(x,y)+p*std::max(x,y);
  };
  for (size_t c=0; c<p; ++c)
    for (size_t b=0; b<=c; ++b)
      for (size_t a=0; a<=b; ++a) {
        const size_t i = index(a,b,c);
        d3[i] = int(rng()%9)-4;
        expected[i] += d3[i];
        const double w = d4[i] = int(rng()%11)-5;
        for (size_t s=0; s<n; ++s) {
          expected[index(a,b,c%n+n*s)] -= w*f.element(c/n,s);
          expected[index(a,b%n+n*s,c)] -= w*f.element(b/n,s);
          if (a%n == c/n) corrected[pair(c%n+n*(a/n),b%n+n*s)] -= w*f.element(b/n,s);
          if (b%n == c/n) corrected[pair(a,c%n+n*s)] -= w*f.element(b/n,s);
        }
        auto subtract = [&](size_t x, size_t y) {
          two[pair(x,y)] -= d3[i];
          commutator[pair(x,y)] -= w;
        };
        if (a%n == c/n) subtract(c%n+n*(a/n), b);
        if (b%n == c/n) subtract(a, c%n+n*(b/n));
      }

  // Apply the remaining commutators only after all substitutions have
  // accumulated. Compare both the uncorrected and diagonal state below.
  for (size_t b=0; b<p; ++b)
    for (size_t a=0; a<=b; ++a) {
      for (size_t s=0; s<n; ++s)
        corrected[pair(a,b%n+n*s)] -= commutator[pair(a,b)]*f.element(b/n,s);
      for (size_t c=b; c<p; ++c) {
        const double w = expected[index(a,b,c)];
        if (a%n == c/n) corrected[pair(c%n+n*(a/n),b)] -= w;
        if (b%n == c/n) corrected[pair(a,c%n+n*(b/n))] -= w;
      }
    }

  csf_ci::CanonicalWeights w(n,2,true,1,4);
  for (size_t s=0; s<2; ++s)
    csf_ci::pack_ci_density_canonical_hi_outer(w,s,f,0.,d1.data(),d2.data(),d3.data(),s ? d4.data() : nullptr);
  for (size_t c=0; c<p; ++c) {
    const auto& block = w.two_blocks[c/w.bw];
    const size_t end = std::min(p,(c/w.bw+1)*w.bw);
    const size_t start = ((c%w.bw)*2+1)*end*(end+1)/2;
    for (size_t b=0; b<=c; ++b) {
      if (w.two_col0[c*(c+1)/2+b] != two[b+p*c])
        throw std::runtime_error("CI two-pair correction mismatch");
      const size_t pos = c*(c+1)/2+b;
      if (w.three_col0[pos] != commutator[b+p*c] ||
          w.two_col0[p*(p+1)/2+pos] != corrected[b+p*c])
        throw std::runtime_error("CI diagonal commutator mismatch");
      for (size_t a=0; a<=b; ++a)
        if (block[start+b*(b+1)/2+a] != expected[index(a,b,c)])
          throw std::runtime_error("CI Fock substitution mismatch");
    }
  }
}

void check_axis(size_t n, size_t inner, size_t groups) {
  Values a(n*inner*groups), b(a.size()), out(n*n,1.), ref(out);
  for (size_t i=0; i<a.size(); ++i) {
    a[i] = int(i%13)-5;
    b[i] = int(i%7)-4;
  }
  for (size_t g=0; g<groups; ++g)
    for (size_t j=0; j<n; ++j)
      for (size_t i=0; i<n; ++i)
        for (size_t r=0; r<inner; ++r)
          ref[i+n*j] -= a[r+inner*(i+n*g)]*b[r+inner*(j+n*g)];
  csf_ci::direct4::subtract_rdm4_axis_product(a.data(),b.data(),int(n),inner,groups,out.data());
  if (out != ref) throw std::runtime_error("direct4 panel mismatch");
}
}

int main(int argc, char** argv) {
  if (argc>2 || (argc==2 && std::string(argv[1])!="--large"))
    throw std::invalid_argument("usage: check_ci_fold [--large]");
  for (size_t n : {1,2,5,6}) {
    check_fold(n,false);
    check_fold(n,true);
    check_axis(n,n,n*n);
    check_axis(n,n*n*n,n*n);
  }
  if (argc==2) check_axis(13,13*13*13,13*13); // One full panel and a short tail.
  std::cout << "CI canonical weights and direct4 panels passed\n";
}
