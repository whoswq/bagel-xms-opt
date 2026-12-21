// SPDX-License-Identifier: GPL-3.0-or-later
// Compare the same binary64 whitening operands with the binary128 sums H
// both before and after rounding to binary64 (R). No SCF or timing runs.
#include <src/global.h>
#include <src/wfn/geometry.h>
#include <src/util/f77.h>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(__FLT128_MANT_DIG__) || __FLT128_MANT_DIG__ != 113 || defined(__FAST_MATH__)
#error full_product requires IEEE binary128 arithmetic without fast-math
#endif

using namespace bagel;
void gpu_whitening(int q, int cols, const double* m, const double* b, double* out, int moduli);

namespace {
constexpr const char* names[] = {"cpu_fp64", "gpu_fp64", "ozaki12", "ozaki14", "ozaki16",
                                 "ozaki18", "ozaki20", "gpu_compensated"};
constexpr int moduli[] = {0, 0, 12, 14, 16, 18, 20, -1};
constexpr size_t method_count = sizeof(names) / sizeof(*names);
static_assert(method_count == sizeof(moduli) / sizeof(*moduli), "Missing method");

// Accumulate squared norms in long double only AFTER subtracting in binary128.
long double square(long double x) { return x*x; }
struct Measurement {
  long double output = 0, rounded_error = 0, high_error = 0;
};
struct Column {
  long double rounded = 0, high = 0, rounding_error = 0, absolute = 0;
  long double direct[2] = {};
  std::array<Measurement, method_count> methods{};
};

std::vector<std::pair<int, int>> columns(int n, bool sample) {
  std::vector<std::pair<int, int>> pairs;
  if (sample) {
    // Match check_whitening.cc, including the smaller strata count for small n.
    const int strata = std::min(32, (n-1)/3);
    for (int a = 1; a <= strata; ++a) {
      const int nu = int(size_t(n-1)*a/strata);
      for (int mu : {nu, nu-1, nu/2}) pairs.emplace_back(mu, nu);
    }
  } else {
    if (size_t(n)*(size_t(n)+1)/2 >= std::numeric_limits<int>::max())
      throw std::runtime_error("Too many AO pairs for the dense GPU probe");
    for (int nu = 0; nu < n; ++nu)
      for (int mu = 0; mu <= nu; ++mu) pairs.emplace_back(mu, nu);
  }
  return pairs;
}
}

int main(int argc, char** argv) try {
  const bool sample = argc == 4 && std::string(argv[3]) == "--sample";
  if (argc != 3 && !sample)
    throw std::runtime_error("Usage: full_product CPU_DF_INPUT.json NEW_OUTPUT.csv [--sample]");
  static_variables();
  auto blocks = PTree(std::string(argv[1])).get_child("bagel");
  if (!blocks->size() || mpi__->size() != 1)
    throw std::runtime_error("Expected a molecular input and one rank");
  const auto mol = *blocks->begin();
  if (mol->get_child_optional("gpu")) throw std::runtime_error("Remove molecule.gpu");
  Geometry geom(mol);
  const auto df = geom.df();
  if (!df || df->block().size() != 1) throw std::runtime_error("Expected single-block CPU DF");
  const int n = geom.nbasis(), q = df->naux();
  if (n < 4 || q <= 0 || std::fegetround() != FE_TONEAREST)
    throw std::runtime_error("Need at least four AOs, a fitting basis and rounding to nearest");
  const auto pairs = columns(n, sample);
  const int cols = int(pairs.size());
  std::unique_ptr<FILE, decltype(&std::fclose)> csv(std::fopen(argv[2], "wx"), std::fclose);
  if (!csv) throw std::runtime_error("Cannot create CSV, use a new output path");
  std::printf("FULL_PRODUCT n=%d q=%d columns=%d mode=%s\n", n, q, cols, sample ? "sample" : "all");
  std::fflush(stdout);
  const double *m = df->data2()->data(), *raw = df->block(0)->data();
  std::vector<double> b(size_t(q)*cols);
  std::vector<__float128> high(b.size());
  std::vector<Column> norms(cols);
  #pragma omp parallel for schedule(static)
  for (int j = 0; j < cols; ++j) {
    const size_t offset = size_t(j)*q;
    const size_t ao = size_t(pairs[j].second)*n + pairs[j].first;
    std::copy_n(raw + ao*q, q, b.data()+offset);
    auto& col = norms[j];
    for (int i = 0; i < q; ++i) {
      __float128 h = 0;
      double mag = 0.;
      for (int k = 0; k < q; ++k) {
        const double x = m[i+size_t(k)*q], y = b[offset+k];
        h += __float128(x)*__float128(y);
        mag += std::abs(x*y);
      }
      high[offset+i] = h;
      const double r = double(h);
      col.rounded += square(r);
      col.high += square(h);
      col.rounding_error += square(h-__float128(r));
      col.absolute += square(mag);
    }
  }
  // Keep O for direct comparisons against both native results. Only one
  // additional binary64 result buffer is needed for all remaining methods.
  std::vector<double> o(b.size()), work(b.size());
  gpu_whitening(q, cols, m, b.data(), o.data(), 18);
  for (size_t method = 0; method < method_count; ++method) {
    const auto setting = moduli[method];
    if (method == 0)
      dgemm_("N", "N", q, cols, q, 1., m, q, b.data(), q, 0., work.data(), q);
    else if (setting != 18)
      gpu_whitening(q, cols, m, b.data(), work.data(), setting);
    const auto& got = setting == 18 ? o : work;
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < cols; ++j) {
      auto& result = norms[j].methods[method];
      for (size_t i = size_t(j)*q; i < size_t(j+1)*q; ++i) {
        const __float128 y = got[i], h = high[i];
        result.output += square(got[i]);
        result.rounded_error += square(y-__float128(double(h)));
        result.high_error += square(y-h);
        if (method < 2) norms[j].direct[method] += square(y-__float128(o[i]));
      }
    }
  }
  FILE* f = csv.get();
  std::fprintf(f, "mu,nu,ref_norm,high_norm,rounding_error,absolute_product_norm,"
                  "cpu_fp64_vs_ozaki18,gpu_fp64_vs_ozaki18");
  for (const auto name : names)
    std::fprintf(f, ",%s_norm,%s_error,%s_high_error", name, name, name);
  std::fputc('\n', f);
  auto emit = [&](long double sum) {
    if (!std::isfinite(sum) || sum < 0.) throw std::runtime_error("Invalid squared norm");
    std::fprintf(f, ",%.18Lg", std::sqrt(sum));
  };
  bool nonzero = false;
  for (int j = 0; j < cols; ++j) {
    const auto& col = norms[j];
    nonzero |= col.high > 0.;
    std::fprintf(f, "%d,%d", pairs[j].first, pairs[j].second);
    for (long double x : {col.rounded, col.high, col.rounding_error, col.absolute, col.direct[0], col.direct[1]})
      emit(x);
    for (const auto& r : col.methods) {
      emit(r.output);
      emit(r.rounded_error);
      emit(r.high_error);
    }
    std::fputc('\n', f);
  }
  if (std::ferror(f) || std::fclose(csv.release())) throw std::runtime_error("CSV write failed");
  if (!nonzero) throw std::runtime_error("Empty reference product");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
