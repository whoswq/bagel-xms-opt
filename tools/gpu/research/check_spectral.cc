// SPDX-License-Identifier: GPL-3.0-or-later
// Independently form the full D V^T J V D on the host. Only the two
// matrix products use MKL. No GEMMul8 or GPU reductions enter this check.
#include <mkl.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using Matrix = std::vector<double>;

// Four dyadic pieces per vector. The leading dot in each DGEMM is
// exactly representable for the chosen grid and normal input range.
// Sum terms through total degree three in binary128 before rounding.
static Matrix multiply(int n, const Matrix& a, const Matrix& b, bool transpose_b) {
  const size_t nn = size_t(n)*n;
  const int bits = (53-int(std::ceil(std::log2(n))))/2;
  auto split = [&](const Matrix& x, bool rows) {
    std::vector<Matrix> chunks(4, Matrix(nn));
    #pragma omp parallel for
    for (int j = 0; j < n; ++j) {
      auto at = [&](int i) { return rows ? j+size_t(n)*i : i+size_t(n)*j; };
      double peak = 0.;
      for (int i = 0; i < n; ++i) peak = std::max(peak, std::abs(x[at(i)]));
      if (!peak) continue;
      double unit = std::ldexp(1., bits-1-std::ilogb(peak));
      for (int i = 0; i < n; ++i) {
        const auto k = at(i);
        double value = x[k], scale = unit;
        for (auto& part : chunks) {
          part[k] = std::nearbyint(value*scale)/scale;
          value -= part[k];
          scale = std::ldexp(scale, bits);
        }
      }
    }
    return chunks;
  };
  const auto left = split(a, true), right = split(b, transpose_b);
  std::vector<__float128> sum(nn);
  Matrix c(nn);
  for (int i = 0; i < 4; ++i)
    for (int j = 0; i+j < 4; ++j) {
      cblas_dgemm(CblasColMajor, CblasNoTrans, transpose_b ? CblasTrans : CblasNoTrans,
                  n,n,n, 1., left[i].data(),n, right[j].data(),n, 0.,c.data(),n);
      #pragma omp parallel for
      for (size_t k = 0; k < nn; ++k) sum[k] += c[k];
    }
  for (size_t k = 0; k < nn; ++k) c[k] = double(sum[k]);
  return c;
}

static Matrix read_matrix(int n, const char* path) {
  Matrix x(size_t(n)*n);
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(x.data()), x.size()*sizeof(double)) || file.peek() != EOF)
    throw std::runtime_error(std::string("Invalid matrix size in ") + path);
  return x;
}

int main(int argc, char** argv) try {
  const bool gram = argc >= 5 && std::string(argv[1]) == "--gram";
  if (!gram && argc != 4)
    throw std::runtime_error("check_residual n raw.bin factors.bin | --gram n X.bin product.bin ...");
  const int n = std::stoi(argv[gram ? 2 : 1]);
  if (n <= 0 || n > 65535) throw std::runtime_error("Invalid dimension");
  const size_t nn = size_t(n)*n;
  if (gram) {
    const auto x = read_matrix(n, argv[3]);
    const auto ref = multiply(n, x, x, true);
    bool any_failed = false;
    for (int i = 4; i < argc; ++i) {
      const auto got = read_matrix(n, argv[i]);
      long double err = 0., a = 0., b = 0.;
      for (size_t k = 0; k < nn; ++k) {
        const long double r = ref[k], value = got[k];
        err += (r-value)*(r-value);
        a += r*r;
        b += value*value;
      }
      const auto norm = std::sqrt(err), scale = std::sqrt(std::max(a,b));
      if (!(scale > 0.) || !std::isfinite(norm) || !std::isfinite(scale))
        throw std::runtime_error("Invalid Gram comparison");
      const bool failed = norm > 1.e-12L*std::max(1.L,scale);
      std::printf("matrix=%s error=%.12Lg relative=%.12Lg failed=%d abs_fallback=%d\n",
                  argv[i], norm, norm/scale, int(failed), int(!failed && norm > 1.e-12L*scale));
      any_failed |= failed;
    }
    return any_failed;
  }
  Matrix a = read_matrix(n, argv[2]), v(nn), d(n);
  std::ifstream factors(argv[3], std::ios::binary);
  if (!factors.read(reinterpret_cast<char*>(v.data()), nn*8) ||
      !factors.read(reinterpret_cast<char*>(d.data()), n*8) ||
      factors.peek() != EOF)
    throw std::runtime_error("Invalid matrix size");
  for (double w : d)
    if (!std::isfinite(w) || w < 0.) throw std::runtime_error("Invalid spectral weight");
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < j; ++i) a[i+size_t(n)*j] = a[j+size_t(n)*i];
  const auto h = multiply(n, multiply(n, v, a, false), v, true);
  long double err = 0., scale = 0.;
  int rank = 0;
  for (int j = 0; j < n; ++j) {
    if (d[j] > 0.) ++rank;
    for (int i = 0; i < n; ++i) {
      const long double got = (long double)d[i]*h[i+size_t(n)*j]*d[j];
      const long double delta = got - double(i == j && d[i] > 0.);
      err += delta*delta;
      scale += got*got;
    }
  }
  if (!rank || !std::isfinite(err) || !std::isfinite(scale))
    throw std::runtime_error("Invalid retained metric");
  const auto norm = std::sqrt(err), denom = std::sqrt(std::max(scale, (long double)rank));
  const bool failed = norm > 1.e-12L*denom;
  std::printf("rank=%d error=%.12Lg relative=%.12Lg failed=%d abs_fallback=0\n",
              rank, norm, norm/denom, int(failed));
  return failed;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
