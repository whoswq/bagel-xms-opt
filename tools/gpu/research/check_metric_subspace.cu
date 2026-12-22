// SPDX-License-Identifier: GPL-3.0-or-later
// Check the retained subspace, correction and workspace limits independently.
#include "metric_check.cuh"
#include <iomanip>
#include <iostream>
using namespace bagel::gpu;
using namespace bagel::gpu::metric_check;

namespace {
bool check_gram(Sample& sample, const vector<double>& reference) {
  const auto d = compare(sample.gram(), sample.gram(&reference));
  std::cout << std::setprecision(12) << "rel_cpu_gram=" << relative(d) << " failed=" << !accepted(d) << std::endl;
  return accepted(d);
}

template<class Op> void expect_failure(Op op, const char* message) {
  const size_t live = device_traffic().live;
  try {
    op();
  } catch (const runtime_error& e) {
    if (std::string(e.what()) != message) throw;
    if (device_traffic().live != live) throw runtime_error("Metric workspace leaked");
    return;
  }
  throw runtime_error(std::string("Expected rejection: ") + message);
}

void analytic(cublasHandle_t h) {
  constexpr int n = 257;
  constexpr double cutoff = 0.125;
  const size_t nn = size_t(n)*n;
  vector<double> a(nn), ref(nn);
  Sample sample(h, n);
  for (int i = 0; i < n; ++i) {
    const double v = 1. + i / 256.;
    a[i * (n + 1)] = v;
    ref[i * (n + 1)] = 1. / std::sqrt(v);
  }
  auto run = [&](const char* name, int rank, double scale = 1.) {
    const auto result = sample.spectral(a, cutoff, SIZE_MAX, scale);
    if (sample.rank != rank || (scale != 1. && !result.steps))
      throw runtime_error(std::string("Unexpected spectral result for ") + name);
    std::cout << name << " rank=" << rank << " steps=" << result.steps << " ";
    if (!check_gram(sample, ref)) throw runtime_error("Incorrect whitener");
  };
  run("full_rank", n);
  run("perturbed", n, 1.00001);
  expect_failure([&] {
    coulomb::InverseHalf solver(h, n, MetricInverse::Spectral, sample.v.p, device_traffic().live);
  }, "Insufficient CUDA metric storage");
  expect_failure([&] { sample.spectral(a, cutoff, device_traffic().live); },
                 "Insufficient GPU memory for spectral metric refinement");
  expect_failure([&] { sample.spectral(a, cutoff, SIZE_MAX, 2.); },
                 "Spectral whitening did not reach the retained-space tolerance");

  // Test strict comparison on a diagonal input before introducing rotations.
  auto set = [&](int i, double v) {
    a[i * (n + 1)] = v;
    ref[i * (n + 1)] = v > cutoff ? 1. / std::sqrt(v) : 0.;
  };
  set(2, -1.);
  run("indefinite", n-1);
  set(2, 0.);
  run("singular", n-1);
  set(2, cutoff);
  run("exact_cutoff", n-1);
  set(2, cutoff * 1.0001);
  run("near_cutoff", n);
  // Each 45 degree rotation couples an excluded direction and an active one.
  for (int i = 0; i < 2; ++i) {
    const int j = n - i - 1;
    const double low = (i + 1) / 32., high = 1.5 + i;
    a[i * (n + 1)] = a[j * (n + 1)] = (high + low) / 2;
    a[i * n + j] = a[j * n + i] = (high - low) / 2;
    ref[i * (n + 1)] = ref[j * (n + 1)] = ref[i * n + j] = ref[j * n + i] = 0.5 / std::sqrt(high);
  }
  run("rotated_rank_loss", n-2);
  for (int i = 2; i < 17; ++i) set(i, 0.03125);
  run("many_discarded", n-17);
  std::fill(a.begin(), a.end(), 0.);
  expect_failure([&] { sample.spectral(a, cutoff); }, "Empty metric subspace");
}
}  // namespace

int main(int argc, char** argv) try {
  Blas h;
  check(cublasCreate(&h.h));
  if (argc == 1) {
    analytic(h.h);
    return 0;
  }
  if (argc != 5) throw runtime_error("check_metric_subspace [n cutoff raw.bin cpu_inverse_half.bin]");
  const int n = std::stoi(argv[1]);
  const double cutoff = std::stod(argv[2]);
  if (n <= 0 || n > 65535 || !(cutoff > 0.) || !std::isfinite(cutoff)) throw runtime_error("Invalid input");
  const size_t nn = size_t(n)*n;
  vector<double> a(nn), cpu(nn);
  read(argv[3], a);
  read(argv[4], cpu);
  Sample sample(h.h, n);
  const double ms = median_ms([&] { sample.spectral(a, cutoff); });
  std::cout << "warm_spectral_ms=" << ms << " rank=" << sample.rank << " ";
  return !check_gram(sample, cpu);
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 2;
}
