// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/util/cuda/resources.h>
#include <src/scf/hf/cuda/resident.h>
#include <src/df/cuda/df_jk.h>
#include <src/util/cuda/runtime.cuh>
#include <cfloat>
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

// Overflow columns of the DIIS ring. Only the new entry is written, once.
// cuBLAS reads older columns directly without staging a copy of the ring.
struct MappedHistory {
  double* host = nullptr;
  double* device = nullptr;
  size_t elements = 0;
  MappedHistory() = default;
  MappedHistory(const MappedHistory&) = delete;
  MappedHistory& operator=(const MappedHistory&) = delete;
  ~MappedHistory() {
    if (host) {
      cudaStreamSynchronize(nullptr);
      cudaFreeHost(host);
    }
  }
  void allocate(DFBackend& df, size_t columns, size_t nn) {
    const size_t bytes = 2 * columns * nn * sizeof(double);
    int id, supported;
    check(cudaGetDevice(&id));
    check(cudaDeviceGetAttribute(&supported, cudaDevAttrCanMapHostMemory, id));
    if (!supported || bytes > df.scf_host_budget())
      throw runtime_error("Insufficient mapped host storage for SCF history");
    check(cudaHostAlloc(reinterpret_cast<void**>(&host), bytes, cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device), host, 0));
    df.reserve_scf_host(bytes);
    elements = columns * nn;
  }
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

// Dsyevd orders the spectrum. Return only the rank to the driver, keeping
// the spectrum and the (potentially rectangular) orthogonalizer on device.
__global__ void overlap_rank(int n, const double* eig, double cutoff, int* rank) {
  bool valid = true;
  int keep = 0;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    valid = valid && isfinite(eig[j]);
    if (eig[j] > cutoff) ++keep;
  }
  if (threadIdx.x == 0) *rank = 0;
  __syncthreads();
  atomicAdd(rank, keep);
  if (!__syncthreads_and(valid) && threadIdx.x == 0) *rank = -1;
}

// Match Matrix::tildex. Full rank uses X = (U D^-1/4)(U D^-1/4)^T.
// If directions are removed, compact the retained columns of U D^-1/2.
__global__ void scale_overlap(int n, int m, const double* eig, const double* vectors, double* out) {
  const int j = blockIdx.x, src = j + n - m;
  const double weight = 1. / sqrt(m == n ? sqrt(eig[src]) : eig[src]);
  for (int i = threadIdx.x; i < n; i += blockDim.x) out[i + j*n] = vectors[i + src*n] * weight;
}

__global__ void shift_virtual(double* a, int n, int occ, double shift) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x + occ;
  if (i < n) a[i + i*n] += shift;
}

// Only the exploratory eigensolve works on a float copy. Keep the original
// projected Fock and the orthonormal basis intact for exact retries.
template<class Out, class In>
__global__ void convert_matrix(const In* in, Out* out, int size) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) out[i] = Out(in[i]);
}

__global__ void polar_factor(double* gram, int k, bool correct) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= k*k) return;
  const double unit = (i % (k+1) == 0) ? 1. : 0.;
  gram[i] = correct ? 1.5*unit - .5*gram[i] : gram[i] - unit;
}

__global__ void orbital_defect(double* fc, const double* u, const float* ev, int m, int size) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) fc[i] -= u[i] * double(ev[i/m]);
}

// One scalar decision covers the entire occupied block. Internal
// degeneracies are harmless, but a small occupied/virtual gap is not.
__global__ void check_trial(const float* ev, const double* norms, int m, int k, int* status) {
  bool valid = true;
  for (int i = threadIdx.x; i < m; i += blockDim.x)
    valid = valid && isfinite(ev[i]) && (!i || ev[i-1] <= ev[i]);
  int sorted = __syncthreads_and(valid);
  if (threadIdx.x) return;
  const double scale = fmax(fabs(double(ev[0])), fabs(double(ev[m-1])));
  const double gap = double(ev[k])-double(ev[k-1]);
  const double noise = FLT_EPSILON * sqrt(double(m)) * scale;
  if (!sorted || !(gap > fmax(32*noise, sqrt(double(FLT_EPSILON))*scale))) *status = 1;
  else if (!(norms[0] <= 64*DBL_EPSILON*sqrt(double(m)*k))) *status = 2;
  else if (!(norms[1] <= fmin(16*sqrt(double(k))*noise, gap/64))) *status = 3;
  else *status = 0;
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
  const int n;
  int m;
  const int occ, depth, nn;
  int count = 0, slot = 0;
  const double one = 1., two = 2., zero = 0., minus = -1.;
  Blas blas;
  Solver solver;
  Buffer<> c, d, h, s, temp, rotation, eig, work, dots;
  Buffer<> focks, errors, system, weights, gram;
  MappedHistory mapped;
  int resident = 0;
  size_t mapped_reads = 0, mapped_writes = 0;
  bool ozaki_orbitals = false;
  const bool adaptive;
  int single_work = 0, trials = 0, accepted = 0, retries = 0, exact_steps = 0;
  bool trial = false;
  const char* precision_reason = "off";
  SCFStep previous{};
  Buffer<int> info, pivots;
  Buffer<SCFStep> result;
  size_t initial_h2d = 0, initial_d2h = 0;

  // A spilled slot is evaluated in the last pair of device buffers. Use
  // that pair directly until the DIIS solve is done, even after wraparound.
  size_t current_offset() const { return size_t(std::min(slot, resident)) * nn; }

  template<class Action>
  void visit_history(const double* local, size_t host_offset, Action action) {
    const int active = std::min(count, resident);
    if (active) action(0, active, local);
    if (count == active) return;
    const auto spilled = [&](int first, int end) {
      if (first >= end) return;
      action(first, end - first, mapped.device + host_offset + size_t(first-resident)*nn);
      mapped_reads += size_t(end-first)*nn*sizeof(double);
    };
    if (slot < resident) {
      spilled(resident, count);
    } else {
      spilled(resident, slot);
      action(slot, 1, local + current_offset());
      spilled(slot+1, count);
    }
  }

  void save_history() {
    if (slot < resident) return;
    const size_t bytes = size_t(nn) * sizeof(double);
    auto dst = mapped.host + size_t(slot-resident)*nn;
    // Keep all history reads and writes on the default stream used by
    // the SCF BLAS handle. Each overwritten entry has no readers left.
    check(cudaMemcpyAsync(dst, focks.p + current_offset(), bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpyAsync(dst + mapped.elements, errors.p + current_offset(), bytes, cudaMemcpyDeviceToHost));
    device_traffic().d2h += 2 * bytes;
    mapped_writes += 2 * bytes;
  }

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

  void orthogonalize(double cutoff) {
    if (!(cutoff >= 0. && std::isfinite(cutoff))) throw runtime_error("Invalid AO overlap threshold");
    const auto start = Clock::now();
    check(cudaMemcpy(rotation.p, s.p, size_t(nn) * sizeof(double), cudaMemcpyDeviceToDevice));
    diagonalize(n);
    overlap_rank<<<1, 256>>>(n, eig.p, cutoff, info.p);
    check(cudaGetLastError());
    info.download(&m, 1);
    if (m < 0) throw runtime_error("Nonfinite AO overlap spectrum");
    if (m < occ) throw runtime_error("AO overlap rank below occupied orbital count");
    if (m != n) {
      ozaki_orbitals = false; // Workspace was sized for square products.
      int required = 0;
      solver_check(cusolverDnDsyevd_bufferSize(solver.handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                               m, rotation.p, m, eig.p, &required));
      if (required < 1 || size_t(required) > work.count)
        throw runtime_error("Insufficient solver workspace for reduced AO rank");
    }
    scale_overlap<<<m, 256>>>(n, m, eig.p, rotation.p, m == n ? rotation.p : c.p);
    check(cudaGetLastError());
    if (m == n)
      check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &one, rotation.p, n, rotation.p, n,
                        &zero, c.p, n));
    check(cudaStreamSynchronize(nullptr));
    std::ostringstream log;
    log << "  CUDA_AO_ORTHOG n=" << n << " rank=" << m << " cutoff=" << cutoff
        << " mode=" << (m == n ? "symmetric" : "canonical")
        << " seconds=" << std::chrono::duration<double>(Clock::now()-start).count();
    std::cout << log.str() << std::endl;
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

  void stop_trials(const char* reason) {
    single_work = 0;
    precision_reason = reason;
  }

  void plan_trials() {
    if (!adaptive) return;
    if (m <= occ) return stop_trials("no_virtual");
    int id, ratio;
    check(cudaGetDevice(&id));
    check(cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, id));
    if (ratio <= 1) return stop_trials("native_fp64");
    // Reuse disposable temporaries and solver scratch. This optimization
    // may never evict DIIS or a DF plane just to make room for a trial.
    auto f = reinterpret_cast<float*>(temp.p);
    const size_t mm = size_t(m)*m;
    if (mm+m > 2*temp.count || size_t(occ)*(m+occ) > work.count)
      return stop_trials("workspace");
    int query = 0;
    auto status = cusolverDnSsyevd_bufferSize(solver.handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                              m, f, m, f+mm, &query);
    if (status != CUSOLVER_STATUS_SUCCESS || query < 1 || size_t(query) > 2*work.count)
      return stop_trials("workspace");
    single_work = query;
    precision_reason = "enabled";
  }

  bool trial_orbitals() {
    ++trials;
    const int mm = m*m, mk = m*occ;
    auto f = reinterpret_cast<float*>(temp.p);
    auto ev = f + mm;
    convert_matrix<<<(size_t(mm)+255)/256,256>>>(rotation.p, f, mm);
    check(cudaGetLastError());
    auto status = cusolverDnSsyevd(solver.handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, m, f, m,
                                    ev, reinterpret_cast<float*>(work.p), single_work, info.p);
    int error = 0;
    if (status == CUSOLVER_STATUS_SUCCESS) info.download(&error, 1);
    if (status != CUSOLVER_STATUS_SUCCESS || error) {
      stop_trials("eigensolver");
      return false;
    }
    // Orthonormalize the retained columns with two FP64 Newton polar
    // iterations. Neither the FP32 eigenvalues nor rotations replace the
    // state used for reporting, level shifts and subsequent exact solves.
    auto u = d.p, v = work.p, g = work.p + mk;
    convert_matrix<<<(size_t(mk)+255)/256,256>>>(f, u, mk);
    check(cudaGetLastError());
    for (int i = 0; i <= 2; ++i) {
      check(cublasDgemm(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, occ, occ, m, &one, u, m, u, m, &zero, g, occ));
      polar_factor<<<(size_t(occ)*occ+255)/256,256>>>(g, occ, i < 2);
      check(cudaGetLastError());
      if (i < 2) {
        check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, m, occ, occ, &one, u, m, g, occ, &zero, v, m));
        std::swap(u, v);
      }
    }
    check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, m, occ, m, &one, rotation.p, m, u, m, &zero, v, m));
    orbital_defect<<<(size_t(mk)+255)/256,256>>>(v, u, ev, m, mk);
    check(cudaGetLastError());
    check(cublasSetPointerMode(blas.h, CUBLAS_POINTER_MODE_DEVICE));
    check(cublasDnrm2(blas.h, occ*occ, g, 1, dots.p));
    check(cublasDnrm2(blas.h, mk, v, 1, dots.p+1));
    check(cublasSetPointerMode(blas.h, CUBLAS_POINTER_MODE_HOST));
    check_trial<<<1,256>>>(ev, dots.p, m, occ, info.p);
    check(cudaGetLastError());
    info.download(&error, 1);
    if (error) {
      stop_trials(error == 1 ? "spectrum" : error == 2 ? "orthogonality" : "defect");
      return false;
    }
    // Only the trial density and occupied orbitals are needed by J/K.
    check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, n, occ, m, &one, c.p, n, u, m, &zero, temp.p, n));
    check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, occ, &two, temp.p, n, temp.p, n, &zero, d.p, n));
    return true;
  }

  void exact_rotation() {
    diagonalize(m);
    product(CUBLAS_OP_N, n, m, m, c.p, n, rotation.p, m, temp.p);
    std::swap(c.p, temp.p); // Both buffers always have nn elements.
    check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, occ, &two, c.p, n, c.p, n, &zero, d.p, n));
    trial = false;
    ++exact_steps;
  }

  // C remains the last FP64 orbital basis during the trial phase.
  void rotate(const double* f, double shift) {
    product(CUBLAS_OP_T, m, n, n, c.p, n, f, n, temp.p);
    product(CUBLAS_OP_N, m, m, n, temp.p, m, c.p, n, rotation.p);
    if (shift != 0. && m > occ) {
      shift_virtual<<<(m-occ+127)/128, 128>>>(rotation.p, m, occ, shift);
      check(cudaGetLastError());
    }
    if (single_work && shift != 0.) stop_trials("level_shift");
    trial = single_work && trial_orbitals();
    if (!trial) exact_rotation();
  }

 public:
  State(DFBackend& backend, int nao, int nmo, int occupied, int history, bool mixed, bool allow_ozaki)
      : df(backend), n(nao), m(nmo), occ(occupied), depth(history), nn(n*n), adaptive(mixed) {
    auto& traffic = device_traffic();
    const size_t before = traffic.live;
    check(cublasCreate(&blas.h));
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    const size_t allowance = df.scf_headroom() ? MemoryBudget{free, total}.available(1., df.scf_headroom()) : 0;
    const size_t budget = before + allowance;
    const size_t ld = size_t(depth) + 1;
    const size_t fixed = (size_t(nn)*6 + ld*ld + n + ld + 2) * sizeof(double)
                       + (ld+1)*sizeof(int) + sizeof(SCFStep);
    if (fixed > allowance) throw runtime_error("Insufficient device budget for resident SCF");
    for (auto* buf : {&c, &d, &h, &s, &temp, &rotation}) buf->resize(nn);
    eig.resize(n);
    info.resize(1);
    dots.resize(2);
    result.resize(1);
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
    // Reserve the solver before placing history columns. DF has already
    // withheld its minimum working set, including the metric and panels.
    const size_t room = (budget - traffic.live)/sizeof(double) - required;
    const size_t pair = 2*size_t(nn), grid = size_t(depth)*depth;
    const bool spill = room / pair < size_t(depth);
    if (depth > 1 && grid <= room && room - grid >= (spill ? pair : pair*depth))
      gram.resize(grid);
    if (spill && !gram.p) throw runtime_error("Insufficient device budget for one SCF history entry");
    const size_t slots = std::min(size_t(depth), (room - gram.count)/pair);
    resident = int(slots) - int(spill);
    focks.resize(slots * nn);
    errors.resize(slots * nn);
    if (spill) mapped.allocate(df, depth-resident, nn);
#ifdef BAGEL_GEMMUL8
    // The three square products reuse the solver workspace sequentially.
    // Preserve the native path on strong FP64 devices, for small or rank-
    // deficient bases, and when scratch would consume >1% of the DF budget.
    if (allow_ozaki && n == m && n >= 512) {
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
              << " resident_history=" << resident << " mapped_bytes=" << 2*mapped.elements*sizeof(double)
              << " incremental_diis=" << int(gram.p != nullptr) << std::endl;
  }

  int initialize(const double* guess, double overlap_threshold, const double* core, const double* overlap) override {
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
    orthogonalize(overlap_threshold);
    rotate(k ? focks.p : h.p, 0.);
    plan_trials();
    initial_h2d = device_traffic().h2d;
    initial_d2h = device_traffic().d2h;
    return m;
  }

 private:
  SCFStep evaluate_density(double nuclear, double threshold) {
    auto f = focks.p + current_offset();
    auto r = errors.p + current_offset();
    df.fock(d.p, trial ? temp.p : c.p, occ, 1., h.p, s.p, f, r, MatrixLocation::Device);
    check(cublasDgeam(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, &one, h.p, n, &one, f, n, temp.p, n));
    check(cublasSetPointerMode(blas.h, CUBLAS_POINTER_MODE_DEVICE));
    check(cublasDdot(blas.h, nn, d.p, 1, temp.p, 1, dots.p));
    check(cublasDdot(blas.h, nn, r, 1, r, 1, dots.p+1));
    check(cublasSetPointerMode(blas.h, CUBLAS_POINTER_MODE_HOST));
    summarize<<<1, 1>>>(dots.p, nuclear, nn, threshold, result.p);
    check(cudaGetLastError());
    SCFStep step;
    result.download(&step, 1);
    return step;
  }

 public:
  SCFStep evaluate(double nuclear, double threshold) override {
    SCFStep step = evaluate_density(nuclear, threshold);
    if (trial) {
      // Re-evaluate a rejected step in the same, still uncommitted DIIS
      // slot. Only FP64 Fock and residual pairs ever enter the history.
      if (step.converged || !std::isfinite(step.energy) || !std::isfinite(step.residual) ||
          step.energy > previous.energy || step.residual >= previous.residual) {
        ++retries;
        stop_trials(step.converged ? "verify" : "progress");
        exact_rotation();
        step = evaluate_density(nuclear, threshold);
      } else ++accepted;
    }
    if (adaptive && step.converged && df.refine_exchange()) {
      ++retries;
      stop_trials("exchange");
      step = evaluate_density(nuclear, threshold);
    }
    if (!std::isfinite(step.energy) || !std::isfinite(step.residual))
      throw runtime_error("Nonfinite resident RHF energy or residual");
    // Switch once, before the residual approaches the single-precision
    // noise floor. A loose convergence threshold still requires FP64.
    if (single_work && step.residual <= std::max(std::sqrt(threshold), std::sqrt(double(FLT_EPSILON))))
      stop_trials("residual");
    previous = step;
    return step;
  }

  void advance(double shift) override {
    count = std::min(count + 1, depth);
    if (gram.p)
      visit_history(errors.p, mapped.elements, [&](int first, int cols, const double* base) {
        check(cublasDgemv(blas.h, CUBLAS_OP_T, nn, cols, &one, base, nn, errors.p + current_offset(), 1,
                          &zero, gram.p + slot*depth + first, 1));
      });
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
      visit_history(focks.p, 0, [&](int first, int cols, const double* base) {
        check(cublasDgemv(blas.h, CUBLAS_OP_N, nn, cols, &one, base, nn, weights.p + first, 1,
                          first ? &one : &zero, d.p, 1));
      });
      rotate(d.p, shift);
    }
    save_history();
    slot = (slot + 1) % depth;
  }

  void download_fock(double* fock) override {
    check(cudaMemcpy(fock, focks.p + current_offset(), nn*sizeof(double), cudaMemcpyDeviceToHost));
    device_traffic().d2h += nn*sizeof(double);
  }

  void download(double* coefficients, double* eigenvalues, double* density) override {
    if (trial) throw runtime_error("Cannot export exploratory SCF orbitals");
    if (adaptive)
      std::cout << "  CUDA_SCF_PRECISION trials=" << trials << " accepted=" << accepted
                << " retries=" << retries << " exact=" << exact_steps << " reason=" << precision_reason
                << " final=fp64" << std::endl;
    std::cout << "  CUDA_SCF_TRANSFERS iteration_h2d=" << device_traffic().h2d - initial_h2d
              << " iteration_d2h=" << device_traffic().d2h - initial_d2h
              << " diis_mapped_read_bytes=" << mapped_reads
              << " diis_mapped_write_bytes=" << mapped_writes << std::endl;
    c.download(coefficients, size_t(n)*m);
    eig.download(eigenvalues, m);
    d.download(density, nn);
  }
};
}  // namespace
#endif

void initialize_device(int device) {
  check(cudaSetDevice(device));
  check(cudaFree(nullptr));
}

bool resident_scf_available() {
#ifdef BAGEL_RESIDENT_SCF
  return true;
#else
  return false;
#endif
}

std::unique_ptr<ResidentSCF> make_resident_scf(DFBackend& df, int n, int m, int occ, int history,
                                               bool adaptive, bool allow_ozaki) {
#ifdef BAGEL_RESIDENT_SCF
  // The Pulay system and AO matrices both use signed 32-bit offsets.
  if (n <= 0 || n > 46340 || m > n || occ <= 0 || occ > m || history < 1 || history >= 46340)
    throw runtime_error("Invalid resident RHF dimensions");
  return std::unique_ptr<ResidentSCF>(new State(df, n, m, occ, history, adaptive, allow_ozaki));
#else
  throw runtime_error("gpu.resident_scf needs a GEMMul8 build with cuSOLVER headers and library");
#endif
}
}  // namespace gpu
}  // namespace bagel
