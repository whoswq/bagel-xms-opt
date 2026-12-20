// SPDX-License-Identifier: GPL-3.0-or-later
// Hold both DF operands fixed. Inspect complete auxiliary vectors, including
// weak and screened columns, and the Frobenius norm of the entire sample.
#include <src/global.h>
#include <src/wfn/geometry.h>
#include <src/util/f77.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#if !defined(__FLT128_MANT_DIG__) || __FLT128_MANT_DIG__ != 113
#error check_whitening requires a host compiler with IEEE binary128
#endif

using namespace bagel;
void gpu_whitening(int q, int cols, const double* m, const double* b, double* out, int moduli);
void time_whitening(int q, int cols, const double* m, const double* b);

namespace {
struct Error {
  long double ref = 0., got = 0., diff = 0.;
  void add(long double x, long double y) {
    ref += x*x;
    got += y*y;
    diff += (x-y)*(x-y);
  }
  long double scale() const { return std::sqrt(std::max(ref, got)); }
  long double norm() const { return std::sqrt(diff); }
  bool failed() const { return norm() > 1.e-12L * std::max(1.L, scale()); }
  bool fallback() const { return !failed() && norm() > 1.e-12L * scale(); }
};
}

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) {
    std::fprintf(stderr, "Usage: check_whitening CPU_DF_INPUT.json [PANEL_COLUMNS]\n");
    return 2;
  }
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
  if (n < 4 || q <= 0) throw std::runtime_error("Need at least four AOs and a fitting basis");
  const double *m = df->data2()->data(), *raw = df->block(0)->data();
  // Every fourth stratum reproduces the earlier 24-column selection for large n.
  const int strata = std::min(32, (n-1)/3), cols = 3*strata;
  std::vector<double> b(size_t(q)*cols), ref(b.size()), got(b.size());
  std::vector<int> mu(cols), nu(cols);
  for (int j = 0; j < cols; ++j) {
    nu[j] = int(size_t(n-1)*(1+j/3)/strata);
    mu[j] = j%3 == 0 ? nu[j] : j%3 == 1 ? nu[j]-1 : nu[j]/2;
    std::copy_n(raw + (size_t(nu[j])*n+mu[j])*q, q, b.data()+size_t(j)*q);
  }
  // Round each completed dot product to binary64 only once. Track the
  // componentwise absolute product as a measure of cancellation.
  std::vector<double> absolute(b.size());
  #pragma omp parallel for schedule(static)
  for (size_t i = 0; i < b.size(); ++i) {
    const double* x = b.data() + (i/q)*q;
    const double* row = m + i%q;
    __float128 sum = 0;
    double mag = 0.;
    for (int k = 0; k < q; ++k) {
      const double a = row[size_t(k)*q];
      sum += __float128(a)*x[k];
      mag += std::abs(a*x[k]);
    }
    ref[i] = double(sum);
    absolute[i] = mag;
  }
  std::printf("SAMPLE n=%d q=%d columns=%d\n", n, q, cols);
  auto compare = [&](const char* name) {
    Error all;
    int failed = 0, fallback = 0, nonzero = 0;
    long double worst = 0.;
    for (int j = 0; j < cols; ++j) {
      Error col;
      long double mag = 0.;
      for (size_t i = size_t(j)*q; i < size_t(j+1)*q; ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i]) || !std::isfinite(absolute[i]))
          throw std::runtime_error("Nonfinite whitening result");
        col.add(ref[i], got[i]);
        all.add(ref[i], got[i]);
        mag += (long double)absolute[i]*absolute[i];
      }
      failed += col.failed();
      fallback += col.fallback();
      nonzero += col.ref > 0.;
      worst = std::max(worst, col.norm());
      std::printf("COLUMN %s %d %d %.17Le %.17Le %.17Le %.17Le\n", name, mu[j], nu[j],
                  col.norm(), std::sqrt(col.ref), std::sqrt(col.got), std::sqrt(mag));
    }
    if (!nonzero) throw std::runtime_error("Empty reference sample");
    std::printf("CHECK %s nonzero=%d max_column=%.12Le failed=%d abs_fallback=%d "
                "matrix_error=%.12Le matrix_scale=%.12Le matrix_failed=%d matrix_abs_fallback=%d\n",
                name, nonzero, worst, failed, fallback, all.norm(), all.scale(),
                int(all.failed()), int(all.fallback()));
    return failed == 0 && !all.failed();
  };
  dgemm_("N","N", q,cols,q, 1.,m,q,b.data(),q, 0.,got.data(),q);
  compare("cpu_fp64");
  bool ok = true;
  for (int moduli : {0, 12, 14, 16, 18, 20, -1}) {
    gpu_whitening(q, cols, m, b.data(), got.data(), moduli);
    const auto label = moduli == 0 ? "gpu_fp64" : moduli < 0 ? "gpu_compensated" :
                       "ozaki" + std::to_string(moduli);
    const bool pass = compare(label.c_str());
    if (moduli == 18 || moduli == -1) ok &= pass;
  }
  if (argc == 3) {
    const int width = std::stoi(argv[2]);
    if (width <= 0 || size_t(width) > size_t(n)*n)
      throw std::runtime_error("Panel width exceeds the full AO tensor");
    time_whitening(q, width, m, raw);
  }
  return ok ? 0 : 1;
}
