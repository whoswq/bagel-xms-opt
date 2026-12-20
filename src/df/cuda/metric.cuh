// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/df/cuda/df_jk.h>
#include <src/util/cuda/runtime.cuh>
#if defined(BAGEL_CUSOLVER) && __has_include(<cusolverDn.h>)
#define BAGEL_METRIC_SOLVER
#include <cusolverDn.h>
#ifdef BAGEL_GEMMUL8
#include <gemmul8.hpp>
#endif
#include <cmath>

namespace bagel {
namespace gpu {
namespace coulomb {
inline void check_solver(cusolverStatus_t status) {
  if (status != CUSOLVER_STATUS_SUCCESS)
    throw runtime_error("cuSOLVER metric status " + std::to_string(int(status)));
}
struct Solver {
  cusolverDnHandle_t h{};
  Solver() { check_solver(cusolverDnCreate(&h)); }
  Solver(const Solver&) = delete;
  Solver& operator=(const Solver&) = delete;
  ~Solver() { cusolverDnDestroy(h); }
};

// Match Matrix::inverse_half: X = U diag(lambda^(-1/4)) with a strict
// cutoff. Only the lower triangle of X X^T needs a matrix product.
__global__ void weight_columns(double* u, const double* eigenvalues, int n, double cutoff) {
  const unsigned j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double v = eigenvalues[j];
  u[i + size_t(n) * j] *= v > cutoff ? 1. / sqrt(sqrt(v)) : 0.;
}

__global__ void spectral_weights(const double* eigenvalues, double* weights, int n, double cutoff) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n) {
    const double lambda = eigenvalues[j];
    weights[j] = lambda > cutoff ? 1. / sqrt(lambda) : 0.;
  }
}

__global__ void complete_upper(double* matrix, int n) {
  __shared__ double tile[32][33];
  const int row = 32 * blockIdx.x, col = 32 * blockIdx.y;
  if (row < col) return;
  const int x = threadIdx.x;
  for (int y = threadIdx.y; y < 32; y += 8)
    if (row+x < n && col+y < row+x) tile[y][x] = matrix[row+x + size_t(col+y) * n];
  __syncthreads();
  for (int y = threadIdx.y; y < 32; y += 8)
    if (row+y < n && col+x < row+y) matrix[col+x + size_t(row+y) * n] = tile[x][y];
}

// All paths start from the same FP64 solver.
// The unmodified input, eigenvectors and scaled columns share one buffer.
class InverseHalf {
  Solver solver;
  cublasHandle_t blas;
  const int n;
  const MetricInverse method;
  const int moduli;
  int solver_size = 0;
  Buffer<> eig, work;
  Buffer<int> info;
  const double one = 1., zero = 0.;

#ifdef BAGEL_GEMMUL8
  auto symmetric_product(const double* x, double* result, void* scratch) {
    // With matching moduli a full product shares the first-use cost of
    // the whitening kernels. The symmetric eigensolve remains FP64.
    if (method == MetricInverse::Ozaki2Gemm)
      return gemmul8::gemm<double>(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &one, x, n, x, n, &zero,
                                   result, n, moduli, true, scratch);
    return gemmul8::syrk<double>(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, x, n, &zero,
                                 result, n, moduli, true, scratch);
  }
#endif

 public:
  InverseHalf(cublasHandle_t h, int dim, MetricInverse mode, double* input, double* output, size_t budget,
              int reconstruction_moduli = 18)
      : blas(h), n(dim), method(mode), moduli(reconstruction_moduli) {
    if (n <= 0 || n > 65535 || mode == MetricInverse::CPU)
      throw runtime_error("Invalid CUDA inverse metric request");
    if (mode != MetricInverse::FP64 && (moduli < 12 || moduli > 20))
      throw runtime_error("Invalid Ozaki II metric modulus count");
    auto fits = [&](size_t bytes) {
      size_t live = device_traffic().live;
      return live <= budget && bytes <= budget - live;
    };
    if (!fits(sizeof(double) * n + sizeof(int))) throw runtime_error("Insufficient CUDA metric storage");
    eig.resize(n);
    info.resize(1);
    check_solver(cusolverDnDsyevd_bufferSize(solver.h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                             n, input, n, eig.p, &solver_size));
    if (solver_size <= 0) throw runtime_error("Invalid CUDA metric eigensolver workspace");
    size_t elements = solver_size;
    if (mode != MetricInverse::FP64 && mode != MetricInverse::Spectral) {
#ifdef BAGEL_GEMMUL8
      const double bytes = symmetric_product(input, output, nullptr).at(0);
      if (!(bytes > 0. && bytes <= budget)) throw runtime_error("Invalid Ozaki II metric workspace");
      elements = std::max(elements, (size_t(bytes) + sizeof(double) - 1) / sizeof(double));
#else
      throw runtime_error("gpu.metric_inverse=ozaki2 requires GEMMul8");
#endif
    }
    if (!fits(elements * sizeof(double))) throw runtime_error("Insufficient CUDA metric workspace");
    work.resize(elements);
  }

  void diagonalize(double* input, vector<double>& spectrum) {
    check_solver(cusolverDnDsyevd(solver.h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, input, n,
                                  eig.p, work.p, solver_size, info.p));
    int status;
    info.download(&status, 1);
    if (status) throw runtime_error("Metric eigensolve failed, info=" + std::to_string(status));
    spectrum.resize(n);
    eig.download(spectrum.data(), n);
    for (double value : spectrum)
      if (!std::isfinite(value)) throw runtime_error("Nonfinite Coulomb eigenvalue");
  }

  void scale(double* vectors, double cutoff) {
    weight_columns<<<dim3((n+255)/256, n), 256>>>(vectors, eig.p, n, cutoff);
    check(cudaGetLastError());
  }

  // In RHF only inner products of auxiliary vectors enter J/K. Apply
  // W = diag(lambda^-1/2) U^T, with W^T W = J^+ on the retained space.
  // Keep weights separate so cancellation in U^T B precedes scaling.
  void spectral_basis(const double* u, double cutoff, double* transpose, double* weights) {
    work.clear();  // The eigensolver scratch is no longer needed.
    spectral_weights<<<(n+255)/256, 256>>>(eig.p, weights, n, cutoff);
    check(cudaGetLastError());
    check(cublasDgeam(blas, CUBLAS_OP_T, CUBLAS_OP_T, n, n, &one, u, n, &zero, u, n, transpose, n));
  }

  void reconstruct(const double* x, double* output) {
    if (method == MetricInverse::Spectral)
      throw runtime_error("Spectral whitening requires separate eigenvalue weights");
    if (method == MetricInverse::FP64)
      check(cublasDsyrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, x, n, &zero, output, n));
#ifdef BAGEL_GEMMUL8
    else
      symmetric_product(x, output, work.p);
#endif
    complete_upper<<<dim3((n+31)/32, (n+31)/32), dim3(32, 8)>>>(output, n);
    check(cudaGetLastError());
  }
};

#ifdef BAGEL_GEMMUL8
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
  product.w = 20;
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
#endif
}  // namespace coulomb
}  // namespace gpu
}  // namespace bagel
#endif
