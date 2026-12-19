// SPDX-License-Identifier: GPL-3.0-or-later
// Compare both reconstructions of the SAME eigenvectors. With no files,
// exercise strict thresholding on a diagonal matrix and an odd-sized tail.
#include <src/df/cuda/metric.cuh>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
using namespace bagel::gpu;

namespace {
void read(const char* file, vector<double>& x) {
  std::ifstream input(file, std::ios::binary);
  if (!input.read(reinterpret_cast<char*>(x.data()), sizeof(double)*x.size()) ||
      input.peek() != std::char_traits<char>::eof())
    throw runtime_error("Expected exactly n*n column-major doubles");
}

template<class Op> double median_ms(Op op) {
  vector<double> times;
  for (int j = 0; j < 9; ++j) {
    auto start = Clock::now();
    op();
    check(cudaStreamSynchronize(nullptr));
    if (j > 1) times.push_back(std::chrono::duration<double, std::milli>(Clock::now()-start).count());
  }
  std::sort(times.begin(), times.end());
  return times[times.size()/2];
}

Norms compare(const vector<double>& x, const vector<double>& ref, int n) {
  Norms norm;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      size_t r = i+size_t(n)*j;
      if (!std::isfinite(x[r]) || !std::isfinite(ref[r]) || x[r] != x[j+size_t(n)*i])
        throw runtime_error("Invalid inverse square root or incomplete symmetry");
      norm.add(x[r], ref[r]);
    }
  return norm;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 1 && argc != 5) throw runtime_error("check_metric [n cutoff raw.bin cpu_inverse_half.bin]");
  const int n = argc == 1 ? 257 : std::stoi(argv[1]);
  const double cutoff = argc == 1 ? 0x1p-24 : std::stod(argv[2]);
  if (n < 1 || n > 65535 || !std::isfinite(cutoff) || cutoff < 0.) throw runtime_error("Invalid dimensions or cutoff");
  const size_t nn = size_t(n)*n;
  vector<double> raw(nn), cpu(nn), fp(nn), oz(nn), full(nn), eig;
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
  Buffer<> x(nn), out(nn);
  coulomb::InverseHalf native(h.h, n, MetricInverse::FP64, x.p, out.p, SIZE_MAX);
  coulomb::InverseHalf ozaki(h.h, n, MetricInverse::Ozaki2, x.p, out.p, SIZE_MAX);
  coulomb::InverseHalf gemm(h.h, n, MetricInverse::Ozaki2Gemm, x.p, out.p, SIZE_MAX);
  x.upload(raw);
  native.diagonalize(x.p, eig);
  const auto removed = std::upper_bound(eig.begin(), eig.end(), cutoff)-eig.begin();
  if (removed == n || (argc == 1 && removed != 3)) throw runtime_error("Incorrect rank");
  native.scale(x.p, cutoff);
  native.reconstruct(x.p, out.p);
  out.download(fp.data(), nn);
  ozaki.reconstruct(x.p, out.p);
  out.download(oz.data(), nn);
  gemm.reconstruct(x.p, out.p);
  out.download(full.data(), nn);
  auto a = compare(fp, cpu, n), b = compare(oz, cpu, n), diff = compare(oz, fp, n);
  auto c = compare(full, cpu, n), alt = compare(full, fp, n);
  const auto rel = [](const Norms& d) { return std::sqrt(d.diff/std::max(d.a,d.b)); };
  const auto accepted = [](const Norms& d) {
    return std::sqrt(d.diff) <= 1.e-12*std::max(1.,std::sqrt(std::max(d.a,d.b)));
  };
  const int cpu_failed = !accepted(a) + !accepted(b) + !accepted(c);
  const int gpu_failed = !accepted(diff) + !accepted(alt);
  std::cout << std::setprecision(12) << "n=" << n << " removed=" << removed << " first_kept=" << eig[removed]
            << " rel_fp64_cpu=" << rel(a) << " rel_ozaki2_cpu=" << rel(b)
            << " rel_gemm_cpu=" << rel(c) << " rel_ozaki2_fp64=" << rel(diff) << " rel_gemm_fp64=" << rel(alt)
            << " cpu_failed=" << cpu_failed << " gpu_failed=" << gpu_failed << std::endl;
  if (argc != 1) {
    std::cout << "warm_fp64_ms=" << median_ms([&] { native.reconstruct(x.p, out.p); })
              << " warm_ozaki2_ms=" << median_ms([&] { ozaki.reconstruct(x.p, out.p); })
              << " warm_gemm_ms=" << median_ms([&] { gemm.reconstruct(x.p, out.p); }) << std::endl;
    // Repeat the whole inverse with preallocated work and a fresh input.
    auto solve_ms = [&](coulomb::InverseHalf& solver) {
      return median_ms([&] {
        x.upload(raw);
        solver.diagonalize(x.p, eig);
        solver.scale(x.p, cutoff);
        solver.reconstruct(x.p, out.p);
      });
    };
    std::cout << "inverse_fp64_ms=" << solve_ms(native) << " inverse_ozaki2_ms=" << solve_ms(ozaki)
              << " inverse_gemm_ms=" << solve_ms(gemm) << std::endl;
  }
  return cpu_failed || gpu_failed;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n",e.what());
  return 2;
}
