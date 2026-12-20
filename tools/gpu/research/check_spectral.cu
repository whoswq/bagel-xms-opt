// SPDX-License-Identifier: GPL-3.0-or-later
// Export the actual factors to the independent CPU residual checker.
#include <src/df/cuda/metric.cuh>
#include <cstdio>
#include <fstream>

namespace bagel::gpu {
static thread_local Traffic& traffic = device_traffic();
__host__ __device__ inline size_t triangle(int i) { return size_t(i)*(i+1)/2; }
#include <src/gpu/ozaki2.cuh>
}
using namespace bagel::gpu;

int main(int argc, char** argv) try {
  if (argc != 1 && argc != 5) throw runtime_error("check_spectral [n cutoff raw.bin factors.bin]");
  const int n = argc == 1 ? 257 : std::stoi(argv[1]);
  const double cutoff = argc == 1 ? 0x1p-24 : std::stod(argv[2]);
  if (n < 1 || n > 65535 || !(cutoff > 0.)) throw runtime_error("Invalid sample");
  const size_t nn = size_t(n)*n;
  vector<double> raw(nn), eig, u(nn), d(n);
  if (argc == 1) {
    for (int j = 0; j < n; ++j) raw[j+size_t(n)*j] = j < 4 ? (j-1)*cutoff : j+1;
  } else {
    std::ifstream f(argv[3], std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(raw.data()), nn*8) || f.peek() != std::char_traits<char>::eof())
      throw runtime_error("Expected n*n FP64 values");
  }
  Blas h;
  check(cublasCreate(&h.h));
  Buffer<> v, original, transpose(nn), weights(n);
  v.upload(raw);
  original.upload(raw);
  coulomb::complete_upper<<<dim3((n+31)/32, (n+31)/32), dim3(32,8)>>>(original.p, n);
  coulomb::InverseHalf solver(h.h, n, MetricInverse::Spectral, v.p, transpose.p, SIZE_MAX);
  solver.diagonalize(v.p, eig);
  const int rank = eig.end() - std::upper_bound(eig.begin(), eig.end(), cutoff);
  if (!rank || (argc == 1 && rank != n-3)) throw runtime_error("Incorrect retained rank");
  oz2::Ops product;
  product.limit = SIZE_MAX;
  const auto result = coulomb::refine_spectral(h.h, solver, n, rank, cutoff, v, original,
                                               transpose, weights, product);
  transpose.download(u.data(), nn);
  weights.download(d.data(), n);
  std::printf("n=%d rank=%d steps=%d initial=%.12g final=%.12g\n",
              n, rank, result.steps, result.initial, result.final);
  if (argc == 1) {
    // A left factor may permute/sign-flip its rows. Test its Gram, not W.
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        double s = 0.;
        for (int k = 0; k < n; ++k) s += u[k+n*i]*u[k+n*j]*d[k]*d[k];
        const double expected = i == j && i >= 3 ? 1./raw[i+n*i] : 0.;
        if (!(std::abs(s-expected) <= 1.e-12*std::max(1.,expected)))
          throw runtime_error("Spectral Gram mismatch");
      }
  } else {
    std::ofstream out(argv[4], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(reinterpret_cast<const char*>(u.data()), nn*8);
    out.write(reinterpret_cast<const char*>(d.data()), n*8);
    out.close();
  }
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
