// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/df/cuda/metric.cuh>
#include <src/util/cuda/ozaki.h>
#if defined(BAGEL_METRIC_SOLVER) && defined(BAGEL_GEMMUL8)
#include <cmath>

namespace bagel {
namespace gpu {
namespace coulomb {
// For V containing the trial eigenvectors, W = D V^T and H = V^T J V.
// Reduce the Frobenius defect of D H D on the retained indices. In the
// same pass form C so that V C implements W <- (I - (W J W^T - P)/2) W.
// P is the retained diagonal mask. Zero weights never enter a division.
__global__ void spectral_step(const double* h, const double* d, int n, double* c, double* defects) {
  __shared__ double sums[256];
  const int j = blockIdx.x, t = threadIdx.x;
  double sq = 0.;
  for (int i = t; i < n; i += blockDim.x) {
    const double unit = double(i == j);
    double update = unit;
    if (d[i] && d[j]) {
      // Use H from the smaller-eigenvalue column of J V for both triangles.
      const double hij = h[size_t(min(i,j))*n + max(i,j)];
      const double residual = d[i]*hij*d[j] - unit;
      sq += residual * residual;
      update -= .5 * residual * (d[i] / d[j]);
    }
    c[size_t(j)*n+i] = update;
  }
  sums[t] = sq;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (t < stride) sums[t] += sums[t+stride];
    __syncthreads();
  }
  if (!t) defects[j] = sums[0];
}

struct SpectralCheck {
  int steps = 0;
  double initial = 0., final = 0.;
};

// Reuse the panelled, budget-aware Ozaki II multiply. The metric products
// need more precision than a typical AO panel as J can span many decades.
template<class Product>
SpectralCheck refine_spectral(cublasHandle_t blas, InverseHalf& solver, int n, int rank,
                              double cutoff, Buffer<>& v, Buffer<>& original, Buffer<>& transpose,
                              Buffer<>& weights, Product& product) {
  const size_t nn = size_t(n)*n;
  solver.spectral_basis(v.p, cutoff, transpose.p, weights.p);
  const size_t live = device_traffic().live;
  if (live > product.limit || (2*nn+n)*sizeof(double) > product.limit-live)
    throw runtime_error("Insufficient GPU memory for spectral metric refinement");
  Buffer<> x(nn), h(nn), defects(n);
  SpectralCheck result;
  product.w = ozaki::Policy::critical;
  for (;;) {
    auto multiply = [&](const double* a, const double* b, double* dst) {
      product.whiten(blas, false, n, n, a, b, dst, nullptr, true);
    };
    multiply(original.p, v.p, x.p);
    multiply(transpose.p, x.p, h.p);
    spectral_step<<<n,256>>>(h.p, weights.p, n, x.p, defects.p);
    check(cudaGetLastError());
    double sum;
    check(cublasDasum(blas, n, defects.p, 1, &sum));
    result.final = std::sqrt(sum / rank);
    if (!result.steps) result.initial = result.final;
    if (result.final <= 1.e-12) return result;
    // Reject a nonlocal or stalled update rather than silently reverting
    // to an unverified whitener. No change to the rank selected by Dsyevd.
    if (!std::isfinite(sum) || sum >= 1. || result.steps >= 3)
      throw runtime_error("Spectral whitening did not reach the retained-space tolerance");
    multiply(v.p, x.p, h.p);
    std::swap(v.p, h.p);  // Equal shapes. No extra device copy.
    solver.spectral_basis(v.p, cutoff, transpose.p, weights.p);
    ++result.steps;
  }
}
}  // namespace coulomb
}  // namespace gpu
}  // namespace bagel
#endif
