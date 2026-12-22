// SPDX-License-Identifier: GPL-3.0-or-later
// Compare the FP64 symmetric inverse square root and the corrected spectral
// left whitener on the same input, including an odd-sized final CUDA tile.
#include "metric_check.cuh"
#include <cstdio>
#include <iomanip>
#include <iostream>
using namespace bagel::gpu;
using namespace bagel::gpu::metric_check;

int main(int argc, char** argv) try {
  if (argc != 1 && argc != 5) throw runtime_error("check_metric [n cutoff raw.bin cpu_inverse_half.bin]");
  const int n = argc == 1 ? 257 : std::stoi(argv[1]);
  const double cutoff = argc == 1 ? 0x1p-24 : std::stod(argv[2]);
  if (n < 1 || n > 65535 || !std::isfinite(cutoff) || cutoff < 0.) throw runtime_error("Invalid dimensions or cutoff");
  const size_t nn = size_t(n)*n;
  vector<double> raw(nn), cpu(nn), fp(nn), eig;
  if (argc == 1) {
    for (int j = 0; j < n; ++j) {
      double x = j < 4 ? (j-1)*cutoff : double(j+1);
      raw[j+size_t(j)*n] = x;
      cpu[j+size_t(j)*n] = x > cutoff ? 1./std::sqrt(x) : 0.;
    }
  } else {
    read(argv[3], raw);
    read(argv[4], cpu);
  }
  Blas h;
  check(cublasCreate(&h.h));
  Sample sample(h.h,n);
  auto native = [&] {
    sample.v.upload(raw);
    coulomb::InverseHalf solver(h.h, n, MetricInverse::FP64, sample.v.p, SIZE_MAX);
    solver.diagonalize(sample.v.p, eig);
    solver.scale(sample.v.p, cutoff);
    solver.reconstruct(sample.v.p, sample.original.p);
  };
  native();
  sample.original.download(fp.data(),nn);
  for (int j = 0; j < n; ++j)
    for (int i = j+1; i < n; ++i)
      if (fp[i+size_t(j)*n] != fp[j+size_t(i)*n]) throw runtime_error("Incomplete FP64 symmetry");
  const auto removed = std::upper_bound(eig.begin(), eig.end(), cutoff) - eig.begin();
  const auto result = sample.spectral(raw, cutoff);
  if (sample.rank != n-removed || (argc == 1 && removed != 3)) throw runtime_error("Incorrect rank");
  const auto gram = sample.gram();
  const auto a = compare(fp, cpu);
  const auto b = compare(gram, sample.gram(&cpu));
  const auto diff = compare(gram, sample.gram(&fp));
  const int cpu_failed = !accepted(a) + !accepted(b);
  const int gpu_failed = !accepted(diff);
  std::cout << std::setprecision(12) << "n=" << n << " removed=" << removed << " first_kept=" << eig[removed]
            << " moduli=20 steps=" << result.steps << " initial=" << result.initial << " final=" << result.final
            << " rel_fp64_cpu=" << relative(a) << " rel_spectral_cpu_gram=" << relative(b)
            << " rel_spectral_fp64_gram=" << relative(diff)
            << " cpu_failed=" << cpu_failed << " gpu_failed=" << gpu_failed << std::endl;
  if (argc != 1)
    std::cout << "inverse_fp64_ms=" << median_ms(native)
              << " inverse_spectral_ms=" << median_ms([&] { sample.spectral(raw, cutoff); }) << std::endl;
  return cpu_failed || gpu_failed;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
