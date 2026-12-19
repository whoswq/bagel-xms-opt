// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/df/cuda/metric.cuh>
#if defined(BAGEL_METRIC_SOLVER) && CUSOLVER_VERSION >= 11403
#define BAGEL_METRIC_CHOLESKY
#include <iostream>
#include <sstream>

namespace bagel {
namespace gpu {
namespace coulomb {
__global__ void zero_upper(double* a, int n) {
  const int r = blockDim.x * blockIdx.x + threadIdx.x, c = blockDim.y * blockIdx.y + threadIdx.y;
  if (r < c && c < n) a[size_t(c) * n + r] = 0.;
}

__global__ void shift_diagonal(double* a, int n, double value) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[size_t(i) * n + i] += value;
}

// Reproducible dense starting block. No basis-specific initial guesses.
__global__ void trial_block(double* x, int size) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) return;
  unsigned u = i + 1;
  u = (u ^ (u >> 16)) * 0x7feb352du;
  u = (u ^ (u >> 15)) * 0x846ca68bu;
  x[i] = double(u ^ (u >> 16)) * (1. / 4294967296.) - 0.5;
}

__global__ void normalize_block(double* z, const double* sigma2, int k) {
  const int i = threadIdx.x, j = blockIdx.x;
  z[j * k + i] *= 1. / sqrt(sigma2[j]);
}

// For SPD J = LL^T let G = L^-1. A left whitener W = G (I-UU^T)
// has W^T W = J^+ if U spans all excluded eigenvectors. This factor
// is not symmetric. Use it only where a single left whitening is needed.
inline bool projected_cholesky(cublasHandle_t blas, int n, double threshold, double* a, double* out, size_t limit,
                               bool profile, bool raw_cpu, Clock::time_point start) {
  constexpr int k = 12, steps = 14;
  if (n <= k || n > 65535 || !(threshold > 0.) || !std::isfinite(threshold)) return false;
  const size_t nn = size_t(n) * n;
  constexpr auto lower = CUBLAS_FILL_MODE_LOWER;
  constexpr auto unit = CUBLAS_DIAG_NON_UNIT;
  constexpr auto job = CUSOLVER_EIG_MODE_VECTOR;
  Solver s;
  int pot = 0, small = 0;
  size_t device = 0, host = 0;
  check_solver(cusolverDnDpotrf_bufferSize(s.h, lower, n, out, n, &pot));
  check_solver(cusolverDnXtrtri_bufferSize(s.h, lower, unit, n, CUDA_R_64F, out, n, &device, &host));
  const size_t live = device_traffic().live;
  const size_t fixed = (nn + 3 * n * k + k * k + k) * sizeof(double) + steps * sizeof(int);
  if (live > limit || fixed > limit - live) return false;
  Buffer<> cert(nn), x(n * k), b(n * k), y(n * k), z(k * k), sigma2(k);
  Buffer<int> info(steps);
  check_solver(cusolverDnDsyevd_bufferSize(s.h, job, lower, k, z.p, k, sigma2.p, &small));
  size_t elements = std::max({size_t(small), size_t(pot), (device + 7) / 8});
  if (elements > (limit - live - fixed) / 8) return false;
  Buffer<> work(elements);
  vector<unsigned char> cpu(host);
  auto success = [&] {
    int code;
    info.download(&code, 1);
    if (code < 0) throw runtime_error("Invalid metric factorization argument " + std::to_string(-code));
    return code == 0;
  };
  const double one = 1., zero = 0., minus = -1.;
  check(cudaMemcpy(out, a, nn * sizeof(double), cudaMemcpyDeviceToDevice));
  auto ready = Clock::now();
  check_solver(cusolverDnDpotrf(s.h, lower, n, out, n, work.p, pot, info.p));
  if (!success()) return false;
  auto fact = Clock::now();
  check_solver(cusolverDnXtrtri(s.h, lower, unit, n, CUDA_R_64F, out, n, work.p, device, cpu.data(), host, info.p));
  if (!success()) return false;
  zero_upper<<<dim3((n + 31) / 32, (n + 7) / 8), dim3(32, 8)>>>(out, n);
  check(cudaGetLastError());
  auto inv = Clock::now();

  // Inverse subspace iteration. Diagonalize the small Gram matrix of
  // Y=G^T G X to recover orthonormal Ritz vectors and inverse scales.
  trial_block<<<(n * k + 255) / 256, 256>>>(x.p, n * k);
  check(cudaGetLastError());
  for (int i = 0; i < steps; ++i) {
    check(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, k, n, &one, out, n, x.p, n, &zero, b.p, n));
    check(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, k, n, &one, out, n, b.p, n, &zero, y.p, n));
    check(cublasDsyrk(blas, lower, CUBLAS_OP_T, k, n, &one, y.p, n, &zero, z.p, k));
    check_solver(cusolverDnDsyevd(s.h, job, lower, k, z.p, k, sigma2.p, work.p, small, info.p + i));
    normalize_block<<<k, k>>>(z.p, sigma2.p, k);
    check(cudaGetLastError());
    check(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, k, k, &one, y.p, n, z.p, k, &zero, x.p, n));
  }
  int codes[steps];
  info.download(codes, steps);
  for (int code : codes)
    if (code != 0) return false;
  double lambda[k];
  sigma2.download(lambda, k);
  int r = 0;
  for (double& v : lambda) {
    if (!(v > 0.) || !std::isfinite(v)) return false;
    v = 1. / std::sqrt(v);
    if (v <= threshold) ++r;
  }
  // Avoid cancellation in G (I-UU^T) for nearly singular unshifted J.
  constexpr double guard = 1.e-3;
  if (r == k || lambda[k - 1] < threshold * guard) return false;
  auto iterated = Clock::now();
  double* u = x.p + n * (k - r);
  double residual = 0., defect = 0., inverse_residual = 0.;
  if (r) {
    // Check against the actual metric, including when only its lower triangle was generated.
    complete_upper<<<dim3((n + 31) / 32, (n + 31) / 32), dim3(32, 8)>>>(a, n);
    check(cudaGetLastError());
    check(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, r, n, &one, a, n, u, n, &zero, b.p, n));
    vector<double> au(n * r), basis(n * r);
    b.download(au.data(), n * r);
    check(cudaMemcpy(basis.data(), u, n * r * sizeof(double), cudaMemcpyDeviceToHost));
    device_traffic().d2h += n * r * sizeof(double);
    for (int j = 0; j < r; ++j) {
      for (int i = 0; i < n; ++i) {
        double d = au[j * n + i] - lambda[k - r + j] * basis[j * n + i];
        residual += d * d;
      }
      for (int l = 0; l < r; ++l) {
        double d = (j == l ? -1. : 0.);
        for (int i = 0; i < n; ++i) d += basis[j * n + i] * basis[l * n + i];
        defect += d * d;
      }
    }
    residual = std::sqrt(residual);
    defect = std::sqrt(defect);
    if (!(defect < 1.e-10 && residual < 0.5 * guard * threshold &&
          lambda[k - r] + 2 * residual < threshold * (1. - guard)))
      return false;

    // A small absolute residual can hide slow convergence within a
    // cluster of tiny eigenvalues. Check the inverse problem as well.
    check(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, r, n, &one, out, n, u, n, &zero, b.p, n));
    check(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, r, n, &one, out, n, b.p, n, &zero, y.p, n));
    y.download(au.data(), n * r);
    for (int j = 0; j < r; ++j)
      for (int i = 0; i < n; ++i) {
        const double d = lambda[k - r + j] * au[j * n + i] - basis[j * n + i];
        inverse_residual += d * d;
      }
    inverse_residual = std::sqrt(inverse_residual);
    if (!(inverse_residual < 1.e-9)) return false;
  }

  // If more than r directions were below the cutoff, a rank-r update
  // could not make this shifted matrix positive definite.
  check(cudaMemcpy(cert.p, a, nn * sizeof(double), cudaMemcpyDeviceToDevice));
  shift_diagonal<<<(n + 255) / 256, 256>>>(cert.p, n, -threshold * (1. + guard));
  check(cudaGetLastError());
  const double lift = 2. * threshold;
  if (r) check(cublasDsyrk(blas, lower, CUBLAS_OP_N, n, r, &lift, u, n, &one, cert.p, n));
  check_solver(cusolverDnDpotrf(s.h, lower, n, cert.p, n, work.p, pot, info.p));
  if (!success()) return false;
  auto verified = Clock::now();
  if (r) {
    // Reuse B = G U from the inverse residual check.
    check(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, r, &minus, b.p, n, u, n, &one, out, n));
  }
  if (profile) {
    check(cudaStreamSynchronize(nullptr));
    auto end = Clock::now();
    std::ostringstream msg;
    msg << "  CUDA_METRIC source=" << (raw_cpu ? "cpu" : "cuda") << " method=projected_cholesky n=" << n
        << " cutoff=" << threshold << " removed=" << r << " last_removed=" << (r ? lambda[k - r] : 0.)
        << " residual=" << residual << " defect=" << defect << " inverse_residual=" << inverse_residual
        << " setup_s=" << std::chrono::duration<double>(ready - start).count()
        << " chol_s=" << std::chrono::duration<double>(fact - ready).count()
        << " trtri_s=" << std::chrono::duration<double>(inv - fact).count()
        << " iter_s=" << std::chrono::duration<double>(iterated - inv).count()
        << " verify_s=" << std::chrono::duration<double>(verified - iterated).count()
        << " project_s=" << std::chrono::duration<double>(end - verified).count()
        << " total_s=" << std::chrono::duration<double>(end - start).count();
    std::cout << msg.str() << std::endl;
  }
  return true;
}
}  // namespace coulomb
}  // namespace gpu
}  // namespace bagel
#endif
