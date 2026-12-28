// SPDX-License-Identifier: GPL-3.0-or-later
// Compile like check_metric_subspace.cu. Optional raw-matrix mode produces
// factors for the independent host residual check in check_spectral.cc.
#include "metric_check.cuh"
#include <iomanip>
#include <iostream>

using namespace bagel::gpu;
using namespace bagel::gpu::metric_check;

namespace {
coulomb::CholeskyCheck run(Sample& s, const vector<double>& raw, double cutoff, size_t budget = SIZE_MAX) {
  s.v.upload(raw);
  s.original.upload(raw);
  coulomb::complete_upper<<<dim3((s.n+31)/32,(s.n+31)/32),dim3(32,8)>>>(s.original.p,s.n);
  check(cudaGetLastError());
  oz2::Ops product;
  product.limit = budget;
  auto result = coulomb::try_cholesky(s.h,s.n,cutoff,s.v,s.original,s.transpose,s.weights,product);
  if (!result.fallback && (product.w != 20 || !product.work.count || !(result.final <= 1.e-12) ||
                           !(result.lower_bound > cutoff+result.margin)))
    throw runtime_error("Missing Cholesky product or full-rank certificate");
  return result;
}

void factors(Sample& sample, const std::string& name) {
  vector<double> w(sample.nn), d(sample.n);
  sample.transpose.download(w.data(),w.size());
  sample.weights.download(d.data(),d.size());
  std::ofstream out(name,std::ios::binary);
  if (!out.write(reinterpret_cast<const char*>(w.data()),w.size()*sizeof(double)) ||
      !out.write(reinterpret_cast<const char*>(d.data()),d.size()*sizeof(double)))
    throw runtime_error("Cannot write metric factors");
}

void analytic(cublasHandle_t h) {
  constexpr int n = 129;
  constexpr double cutoff = 1.e-8;
  Sample s(h,n);
  vector<double> raw(s.nn), inverse(s.nn);
  for (int i=0; i<n; ++i) {
    raw[i*(n+1)] = 1.+i/128.;
    inverse[i*(n+1)] = 1./std::sqrt(raw[i*(n+1)]);
  }
  // Correlated directions with known triangular inverse. Deliberately
  // poison the unused upper triangle to check the lower-triangle contract.
  raw[1] = .5;
  raw[n] = -77.;
  raw[n+1] = 1.25;
  inverse[1] = -.5;
  inverse[n+1] = 1.;
  const size_t live = device_traffic().live;
  auto result = run(s,raw,cutoff);
  if (result.fallback) throw runtime_error(result.fallback);
  if (device_traffic().live != live) throw runtime_error("Leaked Cholesky workspace");
  const auto actual = s.gram();
  if (!accepted(compare(actual,s.gram(&inverse)))) throw runtime_error("Incorrect W^T W");
  std::cout << "full_rank=" << n << " residual=" << result.final << std::endl;
  // Repeat a nearly singular two-by-two block with an analytic inverse.
  // The Schur complement can be recovered exactly before division by 3.
  const double a22 = 4./3.+0x1p-22;
  const double scale = std::sqrt(3.L/(3.L*a22-4.L));
  for (int i=2; i<18; i+=2) {
    const size_t offset = i*(n+1);
    raw[offset] = 3.;
    raw[offset+1] = 2.;
    raw[offset+n+1] = a22;
    inverse[offset] = 1./std::sqrt(3.);
    inverse[offset+1] = -2.*scale/3.;
    inverse[offset+n+1] = scale;
  }
  result = run(s,raw,cutoff);
  if (result.fallback) throw runtime_error(result.fallback);
  const auto ill = s.gram();
  const auto diff = compare(ill,s.gram(&inverse));
  if (!accepted(diff)) throw runtime_error("Incorrect ill-conditioned W^T W");
  std::cout << "ill_conditioned steps=" << result.steps << " initial=" << result.initial
            << " final=" << result.final << " relative_gram=" << relative(diff) << std::endl;
  auto expect = [&](const char* reason, size_t budget = SIZE_MAX) {
    const auto check = run(s,raw,cutoff,budget);
    if (!check.fallback || std::string(check.fallback) != reason || device_traffic().live != live)
      throw runtime_error(std::string("Expected clean rejection: ")+reason);
  };
  expect("budget",live);
  expect("budget",live+(2*s.nn+n)*sizeof(double));
  raw[s.nn-1] = std::numeric_limits<double>::quiet_NaN();
  expect("metric");
  raw[s.nn-1] = std::numeric_limits<double>::infinity();
  expect("metric");
  std::cout << "budget and nonfinite checks passed" << std::endl;
  for (double a : {0.,-1.,cutoff*.5,cutoff,std::nextafter(cutoff,1.)}) {
    raw[s.nn-1] = a;
    expect(a<=0. ? "potrf" : "cutoff");
    s.spectral(raw,cutoff);
    if (s.rank != n-int(a<=cutoff)) throw runtime_error("Unexpected spectral rank");
    std::cout << "fallback eigenvalue=" << std::setprecision(17) << a << " rank=" << s.rank << std::endl;
  }
}
}

int main(int argc, char** argv) try {
  Blas h;
  check(cublasCreate(&h.h));
  if (argc == 1) {
    analytic(h.h);
    return 0;
  }
  if (argc != 5) throw runtime_error("check_cholesky [n cutoff raw.bin output_prefix]");
  const int n = std::stoi(argv[1]);
  const double cutoff = std::stod(argv[2]);
  if (n <= 0 || n > 65535 || !(cutoff>0.) || !std::isfinite(cutoff)) throw runtime_error("Invalid input");
  Sample sample(h.h,n);
  vector<double> raw(sample.nn);
  read(argv[3],raw);
  coulomb::CholeskyCheck c;
  const auto factor = median_ms([&] { c = run(sample,raw,cutoff); });
  if (c.fallback) throw runtime_error(std::string("Cholesky fallback: ")+c.fallback);
  factors(sample,std::string(argv[4])+".cholesky");
  std::cout << "cholesky_ms=" << factor << " steps=" << c.steps << " initial=" << c.initial
            << " final=" << c.final << " lower_bound=" << c.lower_bound << std::endl;
  coulomb::SpectralCheck r;
  const auto eig = median_ms([&] { r = sample.spectral(raw,cutoff); });
  if (sample.rank != n) throw runtime_error("Metric rank mismatch");
  factors(sample,std::string(argv[4])+".spectral");
  std::cout << "spectral_ms=" << eig << " steps=" << r.steps << " initial=" << r.initial
            << " final=" << r.final << std::endl;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 2;
}
