// SPDX-License-Identifier: GPL-3.0-or-later
// Optional build-time probe. Link against the target's LP64 BLAS and run
// with one BLAS worker on an idle core. stdout contains only compiler flags.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
#ifdef __linux__
#include <unistd.h>
#endif

extern "C" void dgemm_(const char*, const char*, const int*, const int*, const int*,
                       const double*, const double*, const int*, const double*, const int*,
                       const double*, double*, const int*);

static double elapsed(int n, int reps) {
  std::vector<double> a(n*n, 1.), b(n*n, .5), c(n*n);
  std::vector<double> samples;
  const double one = 1., zero = 0.;
  for (int sample = -1; sample < 9; ++sample) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i)
      dgemm_("N", "N", &n, &n, &n, &one, a.data(), &n, b.data(), &n, &zero, c.data(), &n);
    const auto end = std::chrono::steady_clock::now();
    if (sample >= 0) samples.push_back(std::chrono::duration<double>(end-start).count()/reps);
  }
  if (c.back() != .5*n) return -1.;
  std::sort(samples.begin(), samples.end());
  return samples[samples.size()/2];
}

int main() {
  const int n = 128;
  const double small = elapsed(1, 50000);
  const double large = elapsed(n, 64);
  if (!(large > small && small > 0.)) {
    std::cerr << "Invalid CPU BLAS probe result\n";
    return 1;
  }
  const double rate = (n*n*n-1) / (large-small);
  const auto latency = std::max(1LL, std::llround(small*rate));
  std::cerr << "single-worker DGEMM 1x1x1 ns=" << small*1.e9
            << " 128x128x128 GMAC/s=" << rate*1.e-9 << '\n';
#if defined(__linux__) && defined(_SC_LEVEL2_CACHE_SIZE)
  const long bytes = sysconf(_SC_LEVEL2_CACHE_SIZE);
  if (bytes > 0) std::cout << "-DBAGEL_NEVPT2_L2_BYTES=" << bytes << " ";
#endif
  std::cout << "-DBAGEL_NEVPT2_GEMM_LATENCY_MACS=" << latency << '\n';
}
