// SPDX-License-Identifier: GPL-3.0-or-later
// Exercise the RHF whitening fallback without device scratch.
#include <src/util/cuda/runtime.cuh>
#include <gemmul8.hpp>
#include <cmath>
#include <cstdio>
#include <vector>
namespace bagel::gpu {
static thread_local Traffic& traffic=device_traffic();
__host__ __device__ inline size_t triangle(int i) { return size_t(i)*(i+1)/2; }
#include <src/gpu/ozaki2.cuh>
}
using namespace bagel::gpu;

// Force the one-column failure of the CRT workspace query. Check both
// sum cancellation and the low bits lost when rounding a product.
void check_whitening_fallback(cublasHandle_t h) {
  constexpr int q = 131, cols = 3;
  std::vector<double> m(q*q), b(q*cols), out(b.size());
  for (int i=0; i<q; ++i) {
    m[i] = 0x1p54;
    m[i+q] = 1.;
    m[i+2*q] = -0x1p54;
    m[i+3*q] = 1. + 0x1p-27;
    m[i+4*q] = -1.;
  }
  b[0] = b[1] = b[2] = 1.;
  b[q+3] = 1. - 0x1p-27;
  b[q+4] = 1.;
  Buffer<> a, x, y(b.size());
  a.upload(m);
  x.upload(b);
  oz2::Ops ops;
  ops.limit = device_traffic().live;
  bool saved = false;
  ops.whiten(h, false, q, cols, a.p, x.p, y.p, &saved, true);
  y.download(out.data(), out.size());
  if (ops.work.count || saved) throw std::runtime_error("expected workspace-free whitening");
  for (int i=0; i<q; ++i)
    if (out[i]!=1. || out[i+q]!=-0x1p-54 || out[i+2*q]!=0.)
      throw std::runtime_error("compensated whitening mismatch");
}

int main() try {
  Blas h;
  check(cublasCreate(&h.h));
  check_whitening_fallback(h.h);
  std::puts("RHF whitening fallback passed");
} catch (const std::exception& e) {
  std::fprintf(stderr,"failed=1 %s\n",e.what());
  return 1;
}
