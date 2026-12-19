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

// Both backends use the same FP64 solver and the same column weights.
// The unmodified input, eigenvectors and scaled columns share one buffer.
class InverseHalf {
  Solver solver;
  cublasHandle_t blas;
  const int n;
  const MetricInverse method;
  int solver_size = 0;
  Buffer<> eig, work;
  Buffer<int> info;
  const double one = 1., zero = 0.;

#ifdef BAGEL_GEMMUL8
  auto symmetric_product(const double* x, double* result, void* scratch) {
    // A full product can share the first-use cost of the 18-modulus
    // GEMM kernels with whitening. Keep a symmetric result in both modes.
    if (method == MetricInverse::Ozaki2Gemm)
      return gemmul8::gemm<double>(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &one, x, n, x, n, &zero,
                                   result, n, 18, true, scratch);
    return gemmul8::syrk<double>(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, x, n, &zero,
                                 result, n, 18, true, scratch);
  }
#endif

 public:
  InverseHalf(cublasHandle_t h, int dim, MetricInverse mode, double* input, double* output, size_t budget)
      : blas(h), n(dim), method(mode) {
    if (n <= 0 || n > 65535 || mode == MetricInverse::CPU)
      throw runtime_error("Invalid CUDA inverse metric request");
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
    if (mode != MetricInverse::FP64) {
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

  void reconstruct(const double* x, double* output) {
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
}  // namespace coulomb
}  // namespace gpu
}  // namespace bagel
#endif
