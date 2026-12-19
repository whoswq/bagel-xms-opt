// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/scf/hf/cuda/resident.h>
#include <src/df/cuda/df_jk.h>
#include <src/util/cuda/runtime.cuh>
#include <cmath>
#include <iostream>
#include <sstream>
#if defined(BAGEL_CUSOLVER) && __has_include(<cusolverDn.h>)
#include <cusolverDn.h>
#ifdef BAGEL_GEMMUL8
#include <gemmul8.hpp>
#endif
#define BAGEL_RESIDENT_SCF
#endif

namespace bagel {
namespace gpu {
#ifdef BAGEL_RESIDENT_SCF
namespace {
void solver_check(cusolverStatus_t status) {
  if (status != CUSOLVER_STATUS_SUCCESS)
    throw runtime_error("cuSOLVER status " + std::to_string(int(status)));
}

struct Solver {
  cusolverDnHandle_t handle{};
  Solver() { solver_check(cusolverDnCreate(&handle)); }
  ~Solver() { cusolverDnDestroy(handle); }
  Solver(const Solver&) = delete;
  Solver& operator=(const Solver&) = delete;
};

// Eigenvalues of -D are sorted in ascending order. The atomic guess uses
// fractional occupations and the same cutoff as Fock<1>.
__global__ void weight_guess(int n, const double* eig, const double* vectors, double* c, int* rank) {
  int j = blockIdx.x;
  if (j == 0) {
    int count = 0;
    while (count < n && eig[count] < -1.e-8) ++count;
    *rank = count;
  }
  if (eig[j] >= -1.e-8) return;
  const double weight = sqrt(-eig[j]);
  for (int i = threadIdx.x; i < n; i += blockDim.x) c[i + j*n] = vectors[i + j*n] * weight;
}

__global__ void shift_virtual(double* a, int n, int occ, double shift) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x + occ;
  if (i < n) a[i + i*n] += shift;
}

// LU destroys the Pulay system. Retain its Gram part in the same physical
// slot order as the residual ring. DGEMV has just updated column 'slot'.
__global__ void constrain(double* a, double* rhs, int count, double* gram, int depth, int slot) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i > count) return;
  const int ld = count + 1;
  if (gram && i < count) {
    // Each pair has one owner. Keep the lower triangle between iterations.
    for (int j = 0; j <= i; ++j) {
      if (i == slot) gram[i + j*depth] = gram[j + i*depth];
      a[i + j*ld] = a[j + i*ld] = gram[i + j*depth];
    }
  }
  a[count + i*ld] = a[i + count*ld] = i == count ? 0. : -1.;
  rhs[i] = i == count ? -1. : 0.;
}

__global__ void summarize(const double* dots, double nuclear, int nn, double threshold, SCFStep* result) {
  result->energy = 0.5 * dots[0] + nuclear;
  result->residual = sqrt(dots[1] / nn);
  result->converged = result->residual < threshold;
}

class State final : public ResidentSCF {
  DFBackend& df;
  const int n, m, occ, depth, nn;
  int count = 0, slot = 0;
  const double one = 1., two = 2., zero = 0., minus = -1.;
  Blas blas;
  Solver solver;
  Buffer<> c, d, h, s, temp, rotation, eig, work, dots;
  Buffer<> focks, errors, system, weights, gram;
  bool ozaki_orbitals = false;
  Buffer<int> info, pivots;
  Buffer<SCFStep> result;
  size_t initial_h2d = 0, initial_d2h = 0;

  void check_info(const char* operation) {
    int status;
    info.download(&status, 1);
    if (status) throw runtime_error(std::string(operation) + " failed, info=" + std::to_string(status));
  }

  void diagonalize(int dim) {
    solver_check(cusolverDnDsyevd(solver.handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                  dim, rotation.p, dim, eig.p, work.p, int(work.count), info.p));
    check_info("SCF symmetric eigensolve");
  }

  void product(cublasOperation_t op, int rows, int cols, int k, const double* a, int lda,
               const double* b, int ldb, double* out) {
#ifdef BAGEL_GEMMUL8
    if (ozaki_orbitals) {
      gemmul8::gemm<double>(blas.h, op, CUBLAS_OP_N, rows, cols, k, &one, a, lda, b, ldb,
                            &zero, out, rows, 18, true, work.p);
      check(cudaGetLastError());
      return;
    }
#endif
    check(cublasDgemm(blas.h, op, CUBLAS_OP_N, rows, cols, k, &one, a, lda, b, ldb, &zero, out, rows));
  }

  // C is initially the (possibly rectangular) orthogonalizer. Thereafter
  // it is the current orbital basis, as in RHF::compute_impl.
  void rotate(const double* f, double shift) {
    product(CUBLAS_OP_T, m, n, n, c.p, n, f, n, temp.p);
    product(CUBLAS_OP_N, m, m, n, temp.p, m, c.p, n, rotation.p);
    if (shift != 0. && m > occ) {
      shift_virtual<<<(m-occ+127)/128, 128>>>(rotation.p, m, occ, shift);
      check(cudaGetLastError());
    }
    diagonalize(m);
    product(CUBLAS_OP_N, n, m, m, c.p, n, rotation.p, m, temp.p);
    std::swap(c.p, temp.p); // Both buffers always have nn elements.
    check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, occ, &two, c.p, n, c.p, n, &zero, d.p, n));
  }

 public:
  State(DFBackend& backend, int nao, int nmo, int occupied, int history)
      : df(backend), n(nao), m(nmo), occ(occupied), depth(history), nn(n*n) {
    const size_t budget = df.budget_bytes();
    const size_t ld = size_t(depth) + 1;
    const size_t size = size_t(nn) * (6 + 2 * size_t(depth)) + ld * ld + n + ld + 2;
    if (size > budget / sizeof(double)) throw runtime_error("Insufficient device budget for resident SCF and DIIS");
    auto& traffic = device_traffic();
    const size_t before = traffic.live;
    check(cublasCreate(&blas.h));
    for (auto* buf : {&c, &d, &h, &s, &temp, &rotation}) buf->resize(nn);
    eig.resize(n);
    info.resize(1);
    dots.resize(2);
    result.resize(1);
    focks.resize(size_t(depth) * nn);
    errors.resize(size_t(depth) * nn);
    system.resize(ld * ld);
    pivots.resize(ld);
    weights.resize(ld);
    int required = 0;
    for (int dim : {n, m}) {
      int query = 0;
      solver_check(cusolverDnDsyevd_bufferSize(solver.handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                               dim, rotation.p, dim, eig.p, &query));
      if (query < 1) throw runtime_error("Invalid SCF eigensolver workspace");
      required = std::max(required, query);
    }
    int lu = 0;
    solver_check(cusolverDnDgetrf_bufferSize(solver.handle, int(ld), int(ld), system.p, int(ld), &lu));
    required = std::max(required, lu);
    if (traffic.live > budget || size_t(required) > (budget - traffic.live) / sizeof(double))
      throw runtime_error("Insufficient device budget for SCF solver workspace");
    if (depth > 1 && depth <= 128 && size_t(depth)*depth + required <= (budget - traffic.live)/sizeof(double))
      gram.resize(size_t(depth)*depth);
#ifdef BAGEL_GEMMUL8
    // The three square products reuse the solver workspace sequentially.
    // Preserve the native path on strong FP64 devices, for small or rank-
    // deficient bases, and when scratch would consume >1% of the DF budget.
    if (n == m && n >= 512) {
      int device, ratio;
      check(cudaGetDevice(&device));
      check(cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, device));
      if (ratio >= 16) {
        double bytes = 0;
        for (auto op : {CUBLAS_OP_T, CUBLAS_OP_N}) {
          const auto query = gemmul8::gemm<double>(blas.h, op, CUBLAS_OP_N, n, n, n, &one, c.p, n, d.p, n,
                                                   &zero, temp.p, n, 18, true, nullptr);
          if (query.empty() || !(query[0] > 0. && query[0] <= budget/100)) {
            bytes = 0;
            break;
          }
          bytes = std::max(bytes, query[0]);
        }
        const size_t elements = (size_t(bytes) + sizeof(double) - 1) / sizeof(double);
        if (elements && elements <= (budget - traffic.live)/sizeof(double) && elements <= 2147483647) {
          required = std::max(required, int(elements));
          ozaki_orbitals = true;
        }
      }
    }
#endif
    work.resize(required);
    std::cout << "  CUDA_RESIDENT_SCF n=" << n << " m=" << m << " nocc=" << occ << " history=" << depth
              << " state_bytes=" << traffic.live - before << " orbital_moduli=" << (ozaki_orbitals ? 18 : 0)
              << " incremental_diis=" << int(gram.p != nullptr) << std::endl;
  }

  void initialize(const double* guess, const double* x, const double* core, const double* overlap) override {
    h.upload(core, nn);
    s.upload(overlap, nn);
    d.upload(guess, nn);
    check(cublasDgeam(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, &minus, d.p, n, &zero, d.p, n, rotation.p, n));
    diagonalize(n);
    weight_guess<<<n, 128>>>(n, eig.p, rotation.p, c.p, info.p);
    check(cudaGetLastError());
    int k;
    info.download(&k, 1);
    if (k) df.fock(d.p, c.p, k, 0.5, h.p, nullptr, focks.p, nullptr, MatrixLocation::Device);
    c.upload(x, size_t(n) * m);
    rotate(k ? focks.p : h.p, 0.);
    initial_h2d = device_traffic().h2d;
    initial_d2h = device_traffic().d2h;
  }

  SCFStep evaluate(double nuclear, double threshold) override {
    auto f = focks.p + size_t(slot)*nn;
    auto r = errors.p + size_t(slot)*nn;
    df.fock(d.p, c.p, occ, 1., h.p, s.p, f, r, MatrixLocation::Device);
    check(cublasDgeam(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, &one, h.p, n, &one, f, n, temp.p, n));
    check(cublasSetPointerMode(blas.h, CUBLAS_POINTER_MODE_DEVICE));
    check(cublasDdot(blas.h, nn, d.p, 1, temp.p, 1, dots.p));
    check(cublasDdot(blas.h, nn, r, 1, r, 1, dots.p+1));
    check(cublasSetPointerMode(blas.h, CUBLAS_POINTER_MODE_HOST));
    summarize<<<1, 1>>>(dots.p, nuclear, nn, threshold, result.p);
    check(cudaGetLastError());
    SCFStep step;
    result.download(&step, 1);
    if (!std::isfinite(step.energy) || !std::isfinite(step.residual))
      throw runtime_error("Nonfinite resident RHF energy or residual");
    return step;
  }

  void advance(double shift) override {
    count = std::min(count + 1, depth);
    if (gram.p)
      check(cublasDgemv(blas.h, CUBLAS_OP_T, nn, count, &one, errors.p, nn, errors.p + size_t(slot)*nn, 1,
                        &zero, gram.p + slot*depth, 1));
    if (count == 1) {
      rotate(focks.p, shift);
    } else {
      // History columns form a ring. The same permutation of F and R
      // leaves the Pulay constraint and extrapolation unchanged.
      const int ld = count + 1;
      if (!gram.p)
        check(cublasDgemm(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, count, count, nn, &one, errors.p, nn,
                          errors.p, nn, &zero, system.p, ld));
      constrain<<<(ld+127)/128, 128>>>(system.p, weights.p, count, gram.p, depth, slot);
      check(cudaGetLastError());
      solver_check(cusolverDnDgetrf(solver.handle, ld, ld, system.p, ld, work.p, pivots.p, info.p));
      check_info("DIIS factorization");
      solver_check(cusolverDnDgetrs(solver.handle, CUBLAS_OP_N, ld, 1, system.p, ld, pivots.p, weights.p, ld, info.p));
      check_info("DIIS solve");
      // No more use for the old density. rotate() replaces it with 2 C C^T.
      check(cublasDgemv(blas.h, CUBLAS_OP_N, nn, count, &one, focks.p, nn, weights.p, 1, &zero, d.p, 1));
      rotate(d.p, shift);
    }
    slot = (slot + 1) % depth;
  }

  void download(double* coefficients, double* eigenvalues, double* density) override {
    std::cout << "  CUDA_SCF_TRANSFERS iteration_h2d=" << device_traffic().h2d - initial_h2d
              << " iteration_d2h=" << device_traffic().d2h - initial_d2h << std::endl;
    c.download(coefficients, size_t(n)*m);
    eig.download(eigenvalues, m);
    d.download(density, nn);
  }
};
}  // namespace
#endif

std::unique_ptr<ResidentSCF> make_resident_scf(DFBackend& df, int n, int m, int occ, int history) {
#ifdef BAGEL_RESIDENT_SCF
  if (n <= 0 || n > 46340 || m > n || occ <= 0 || occ > m || history < 1 || history >= 2147483647)
    throw runtime_error("Invalid resident RHF dimensions");
  return std::unique_ptr<ResidentSCF>(new State(df, n, m, occ, history));
#else
  throw runtime_error("gpu.resident_scf needs a GEMMul8 build with cuSOLVER headers and library");
#endif
}
}  // namespace gpu
}  // namespace bagel
