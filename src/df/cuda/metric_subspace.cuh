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

// A full-rank whitener is stored as W with unit row weights. This gives
// the same (W B,I) handoff to downstream consumers as the spectral basis.
__global__ void initialize_inverse(int n, double* w, double* weights) {
  const int i = blockIdx.x*blockDim.x + threadIdx.x, j = blockIdx.y;
  if (i < n) {
    w[i+size_t(j)*n] = double(i == j);
    if (i == j) weights[j] = 1.;
  }
}

// H = W M W^T, E = H-I. Split E = T + T^T with T lower triangular.
// W <- (I-T) W cancels the first-order error without filling W's upper
// triangle. Use the upper half of W (M W^T) for T: M W^T is nearly L,
// so products above the diagonal suffer less cancellation. Check both
// triangles of the actual product, including any loss of symmetry.
__global__ void cholesky_step(const double* h, int n, double* update, double* defects) {
  __shared__ double sums[256];
  const int j = blockIdx.x, t = threadIdx.x;
  double sq = 0.;
  for (int i = t; i < n; i += blockDim.x) {
    const size_t ij = i+size_t(j)*n;
    const double delta = h[ij] - double(i == j);
    sq += delta*delta;
    update[ij] = i < j ? 0. : (i == j ? 1. - .5*delta : -h[j+size_t(i)*n]);
  }
  sums[t] = sq;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (t < stride) sums[t] += sums[t+stride];
    __syncthreads();
  }
  if (!t) defects[j] = sums[0];
}

struct CholeskyCheck : SpectralCheck {
  const char* fallback = nullptr;
  double lower_bound = 0., margin = 0.;
  Clock::time_point factorized;
};

// The factorization is only an initial guess. Test against the original
// FP64 metric and retain the eigenvalue-cutoff path on every rejection.
// scratch and w have n*n entries, and both may be overwritten on failure.
template<class Product>
CholeskyCheck try_cholesky(cublasHandle_t blas, int n, double cutoff, Buffer<>& scratch,
                            const Buffer<>& original, Buffer<>& w, Buffer<>& weights, Product& product) {
  CholeskyCheck result;
  auto reject = [&](const char* reason) {
    result.fallback = reason;
    return result;
  };
  const size_t nn = size_t(n)*n;
  if (n <= 0 || nn > size_t(std::numeric_limits<int>::max())) return reject("size");
  auto fits = [&](size_t bytes) {
    const size_t live = device_traffic().live;
    return live <= product.limit && bytes <= product.limit-live;
  };
  if (!fits((2*nn+n)*sizeof(double))) return reject("budget");
  const double one = 1., zero = 0.;
  product.w = ozaki::Policy::critical;
  // Probe the smallest panel before factoring. If even this panel cannot
  // be encoded, the spectral solver owns the compensated fallback. Avoid
  // doing a full compensated matrix product only to throw the result away.
  const double bytes = gemmul8::gemm<double>(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, 1, n,
      &one, original.p, n, scratch.p, n, &zero, w.p, n, product.w, product.fast, nullptr).at(0);
  if (!(bytes > 0. && bytes < 1.e12) || !fits((2*nn+n)*sizeof(double)+size_t(bytes))) return reject("budget");
  double norm;
  check(cublasDnrm2(blas, int(nn), original.p, 1, &norm));
  if (!(norm > 0.) || !std::isfinite(norm)) return reject("metric");
  result.margin = 64.*std::numeric_limits<double>::epsilon()*std::max(1., norm);
  {
    Solver solver;
    int size = 0, status = 0;
    check_solver(cusolverDnDpotrf_bufferSize(solver.h, CUBLAS_FILL_MODE_LOWER, n, scratch.p, n, &size));
    if (size < 0 || !fits(size_t(size)*sizeof(double) + sizeof(int))) return reject("budget");
    Buffer<> work(size);
    Buffer<int> info(1);
    check_solver(cusolverDnDpotrf(solver.h, CUBLAS_FILL_MODE_LOWER, n, scratch.p, n, work.p, size, info.p));
    info.download(&status, 1);
    if (status) return reject("potrf");
    initialize_inverse<<<dim3((n+255)/256,n), 256>>>(n, w.p, weights.p);
    check(cudaGetLastError());
    check(cublasDtrsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                      CUBLAS_DIAG_NON_UNIT, n, n, &one, scratch.p, n, w.p, n));
  }
  result.factorized = Clock::now();
  Buffer<> x(nn), h(nn), defects(n);
  auto multiply = [&](const double* a, const double* b, double* dst) {
    product.whiten(blas, false, n, n, a, b, dst, nullptr, true);
  };
  for (;;) {
    check(cublasDnrm2(blas, int(nn), w.p, 1, &norm));
    if (!(norm > 0.) || !std::isfinite(norm)) return reject("inverse");
    const double inverse_trace = 1. / (norm*norm);
    if (!std::isfinite(inverse_trace) || !(inverse_trace > cutoff + result.margin)) return reject("cutoff");
    check(cublasDgeam(blas, CUBLAS_OP_T, CUBLAS_OP_T, n, n, &one, w.p, n, &zero, w.p, n, scratch.p, n));
    multiply(original.p, scratch.p, x.p);
    if (!product.work.count) return reject("budget");
    multiply(w.p, x.p, h.p);
    cholesky_step<<<n,256>>>(h.p, n, x.p, defects.p);
    check(cudaGetLastError());
    double sum;
    check(cublasDasum(blas, n, defects.p, 1, &sum));
    if (!std::isfinite(sum) || sum >= 1.) return reject("defect");
    result.final = std::sqrt(sum / n);
    if (!result.steps) result.initial = result.final;
    // M = W^-1(I+E)W^-T implies lambda_min(M) >=
    // (1-||E||_F) / ||W||_F^2. An inconclusive bound is not a rank decision.
    result.lower_bound = (1.-std::sqrt(sum))*inverse_trace;
    if (!(result.lower_bound > cutoff + result.margin)) return reject("cutoff");
    if (result.final <= 1.e-12) return result;
    if (result.steps >= 3) return reject("refinement");
    multiply(x.p, w.p, h.p);
    std::swap(w.p, h.p);
    ++result.steps;
  }
}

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
