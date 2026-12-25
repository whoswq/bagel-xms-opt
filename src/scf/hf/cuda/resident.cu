// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/util/cuda/resources.h>
#include <src/util/cuda/ozaki.cuh>
#include <src/scf/hf/cuda/resident.h>
#include <src/df/cuda/df_jk.h>
#include <src/util/cuda/runtime.cuh>
#include <cfloat>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <sstream>
#if defined(BAGEL_CUSOLVER) && __has_include(<cusolverDn.h>)
#include <cusolverDn.h>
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
  void allocate(DFBackend& df, size_t columns, size_t nn, int matrices) {
    const size_t bytes = matrices * columns * nn * sizeof(double);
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

__global__ void average_cv(int m, int na, int nb, double* a, double* b) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nb * (m - na)) return;
  const int closed = i % nb, virt = na + i / nb;
  const int lower = virt + m * closed, upper = closed + m * virt;
  a[lower] = b[lower] = a[upper] = b[upper] = 0.5 * (a[lower] + b[lower]);
}

__global__ void summarize(const double* dots, double nuclear, int nn, double threshold, SCFStep* result, bool spin) {
  result->energy = (spin ? 0.25 * (dots[0] + dots[2]) : 0.5 * dots[0]) + nuclear;
  result->residual = sqrt(dots[1] / nn);
  result->converged = result->residual < threshold;
}

class State final : public ResidentSCF {
  DFBackend& df;
  const int n;
  int m;
  const int occ, depth, nn;
  const SpinOptions spin;
  const bool open;
  int advances = 0;
  size_t spin_contractions = 0;
  int count = 0, slot = 0;
  const double one = 1., two = 2., zero = 0., minus = -1.;
  Blas blas;
  Solver solver;
  Buffer<> c, d, h, s, temp, rotation, eig, work, dots;
  Buffer<> focks, errors, system, weights, gram;
  // Only open shells allocate these. The two Fock rings share one residual,
  // one Pulay system and a common set of extrapolation weights.
  Buffer<> cb, da, db, basis, rotation_b, eig_b, focks_b;
  MappedHistory mapped;
  int resident = 0;
  size_t mapped_reads = 0, mapped_writes = 0;
  bool ozaki_orbitals = false;
  ozaki::Stats residual, natural;
  bool split_residual = false;
  int orbital_moduli;
  const int iteration_moduli;
  int fast_evaluations = 0, final_evaluations = 0;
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
    if (open)
      check(cudaMemcpyAsync(dst + 2*mapped.elements, focks_b.p + current_offset(), bytes, cudaMemcpyDeviceToHost));
    device_traffic().d2h += (open ? 3 : 2) * bytes;
    mapped_writes += (open ? 3 : 2) * bytes;
  }

  void check_info(const char* operation) {
    int status;
    info.download(&status, 1);
    if (status) throw runtime_error(std::string(operation) + " failed, info=" + std::to_string(status));
  }

  void diagonalize(int dim, bool beta = false) {
    solver_check(cusolverDnDsyevd(solver.handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                  dim, beta ? rotation_b.p : rotation.p, dim, beta ? eig_b.p : eig.p,
                                  work.p, int(work.count), info.p));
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

  // All operands are compact, column-major arrays. Use the same dimensions
  // and leading strides for the workspace query and the actual contraction.
  struct Shape {
    int rows, cols, k;
    cublasOperation_t left = CUBLAS_OP_N, right = CUBLAS_OP_N;
    int lda() const { return left == CUBLAS_OP_N ? rows : k; }
    int ldb() const { return right == CUBLAS_OP_N ? k : cols; }
#ifdef BAGEL_GEMMUL8
    bool operator==(const Shape& p) const {
      return rows == p.rows && cols == p.cols && k == p.k && left == p.left && right == p.right;
    }
#endif
  };

#ifdef BAGEL_GEMMUL8
  enum class Choice { probe, native, ozaki18 };
  struct Route {
    Shape shape;
    bool add;
    Choice choice = Choice::probe;
  };
  vector<Route> routes;

  size_t workspace(int count, size_t limit, std::initializer_list<Shape> shapes) {
    size_t bytes = 0;
    for (const auto& p : shapes) {
      const auto query = gemmul8::gemm<double>(blas.h, p.left, p.right, p.rows, p.cols, p.k,
                                              &one, c.p, p.lda(), d.p, p.ldb(), &zero, temp.p,
                                              p.rows, count, true, nullptr);
      if (query.empty() || !(query[0] > 0. && query[0] <= limit)) return 0;
      bytes = std::max(bytes, size_t(query[0]));
    }
    return (bytes + sizeof(double) - 1) / sizeof(double);
  }

  size_t orbital_workspace(int count, size_t limit) {
    return workspace(count, limit, {{n,n,n,CUBLAS_OP_T}, {n,n,n}});
  }

  // Share the solver allocation. Each candidate needs its GEMMul8 scratch
  // and one output for calibration. Validation reuses the scratch afterwards.
  void plan_products(int sms, size_t limit, int& required) {
    const size_t min_work = size_t(std::max(64, sms)) * 65536;
    auto plan = [&](Shape p, bool add = false) {
      const size_t output = size_t(p.rows)*p.cols;
      if (output*p.k < min_work || p.k > 65536 || std::max(p.rows,p.cols) > 65535) return;
      for (const auto& route : routes)
        if (p == route.shape && add == route.add) return;
      const size_t scratch = workspace(ozaki::Policy::correction, limit, {p});
      if (!scratch) return;
      const size_t guard = ozaki::detail::validation_bytes / sizeof(double);
      const size_t need = std::max(guard, scratch) + output;
      if (need > limit/sizeof(double) || need > 2147483647) return;
      required = std::max(required, int(need));
      routes.push_back({p, add});
    };
    if (!open) {
      plan({n,occ,n});
      plan({n,n,occ,CUBLAS_OP_N,CUBLAS_OP_T});
      split_residual = !routes.empty();
      return;
    }
    plan({n,n,n});
    if (spin.beta) plan({n,n,n}, true);
    if (spin.restricted) {
      plan({m,n,n,CUBLAS_OP_T});
      plan({m,n,n});
      plan({m,m,n,CUBLAS_OP_N,CUBLAS_OP_T});
      plan({n,m,m});
    }
  }
#endif

  void product(Shape p, const double* a, const double* b, double* out, int moduli,
               double alpha = 1., double beta = 0.) {
#ifdef BAGEL_GEMMUL8
    if (moduli) {
      gemmul8::gemm<double>(blas.h, p.left, p.right, p.rows, p.cols, p.k, &alpha,
                            a, p.lda(), b, p.ldb(), &beta, out, p.rows, moduli, true, work.p);
      check(cudaGetLastError());
      return;
    }
#endif
    check(cublasDgemm(blas.h, p.left, p.right, p.rows, p.cols, p.k, &alpha, a, p.lda(),
                      b, p.ldb(), &beta, out, p.rows));
  }

  int orbital_precision() const { return ozaki_orbitals ? orbital_moduli : 0; }

  // A route lives for this SCF only. Unplanned shapes (including a changed
  // overlap rank) take DGEMM without querying or resizing any workspace.
  void adaptive(ozaki::Stats& stats, Shape p, const double* a, const double* b, double* out,
                double alpha = 1., double beta = 0.) {
#ifdef BAGEL_GEMMUL8
    constexpr int moduli = ozaki::Policy::correction;
    for (auto& route : routes) {
      if (!(p == route.shape) || route.add != (beta != 0.)) continue;
      if (route.choice == Choice::native) break;
      if (route.choice == Choice::ozaki18) {
        product(p, a, b, out, moduli, alpha, beta);
        ++stats.ozaki_calls;
        return;
      }
      const size_t count = size_t(p.rows)*p.cols;
      auto trial = work.p + work.count - count;
      auto reset = [&] {
        if (beta) check(cudaMemcpyAsync(trial, out, count*sizeof(double), cudaMemcpyDeviceToDevice));
      };
      // Warm both kernels. Time only production operations. Validate the
      // first output once, without scanning or synchronizing future inputs.
      reset();
      product(p, a, b, trial, 0, alpha, beta);
      reset();
      product(p, a, b, trial, moduli, alpha, beta);
      reset();
      ozaki::detail::Event start, middle, stop;
      start.record(nullptr);
      product(p, a, b, trial, moduli, alpha, beta);
      middle.record(nullptr);
      product(p, a, b, out, 0, alpha, beta);
      stop.record(nullptr);
      const auto diff = ozaki::detail::validate(nullptr, work.p, count, out, trial);
      const float oz = middle.since(start), fp = stop.since(middle);
      const double error = diff.error / std::max(1., diff.scale);
      const bool valid = diff.finite && error <= 1.e-12;
      const bool use = valid && oz > 0 && oz < 0.9f*fp;
      ++stats.ozaki_probes;
      route.choice = use ? Choice::ozaki18 : Choice::native;
      if (use) {
        check(cudaMemcpyAsync(out, trial, count*sizeof(double), cudaMemcpyDeviceToDevice));
        ++stats.ozaki_calls;
      } else ++stats.fp64_calls;
      std::ostringstream log;
      log << "  CUDA_SCF_ROUTE m=" << p.rows << " n=" << p.cols << " k=" << p.k
          << " op=" << (p.left == CUBLAS_OP_N ? 'N' : 'T') << (p.right == CUBLAS_OP_N ? 'N' : 'T')
          << " add=" << route.add << " fp64_us=" << 1000*fp << " ozaki_us=" << 1000*oz
          << " error=" << error << " valid=" << valid << " moduli=" << (use ? moduli : 0);
      std::cout << log.str() << std::endl;
      return;
    }
#endif
    product(p, a, b, out, 0, alpha, beta);
    ++stats.fp64_calls;
  }

  void set_precision(int moduli) {
    df.exchange_precision(moduli);
#ifdef BAGEL_GEMMUL8
    if (ozaki_orbitals && !orbital_workspace(moduli, work.count * sizeof(double)))
      ozaki_orbitals = false;
#endif
    orbital_moduli = moduli;
    std::cout << "  CUDA_SCF_PHASE iteration_moduli=" << moduli
              << " orbital_moduli=" << (ozaki_orbitals ? moduli : 0) << std::endl;
  }

  void project(const double* orbitals, const double* f, double* out) {
    product({m,n,n,CUBLAS_OP_T}, orbitals, f, temp.p, orbital_precision());
    product({m,m,n}, temp.p, orbitals, out, orbital_precision());
  }

  void density(const double* orbitals, int occupied, double* out) {
    if (!occupied) check(cudaMemsetAsync(out, 0, size_t(nn)*sizeof(double)));
    else check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, occupied, &two, orbitals, n,
                           orbitals, n, &zero, out, n));
  }

  void rotate(const double* f, double shift) {
    project(c.p, f, rotation.p);
    if (shift != 0. && m > occ) {
      shift_virtual<<<(m-occ+127)/128, 128>>>(rotation.p, m, occ, shift);
      check(cudaGetLastError());
    }
    diagonalize(m);
    product({n,m,m}, c.p, rotation.p, temp.p, orbital_precision());
    std::swap(c.p, temp.p); // Both buffers always have nn elements.
    density(c.p, occ, open ? da.p : d.p);
  }

  void combine_density() {
    const double half = .5;
    check(cublasDgeam(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, &half, da.p, n, &half, db.p, n, d.p, n));
  }

  // UHF calls this only for reference export. Keep its original precision.
  void natural_basis() {
    auto transform = [&](Shape p, const double* a, const double* b, double* out,
                         double alpha = 1., int fallback = 0) {
      // Do not start calibration on a one-shot, first-step export.
      if (spin.restricted && advances) adaptive(natural, p, a, b, out, alpha);
      else product(p, a, b, out, spin.restricted ? 0 : fallback, alpha);
    };
    transform({m,n,n,CUBLAS_OP_T}, c.p, s.p, temp.p);
    transform({m,n,n}, temp.p, d.p, rotation_b.p);
    transform({m,m,n,CUBLAS_OP_N,CUBLAS_OP_T}, rotation_b.p, temp.p, rotation.p, -1.);
    diagonalize(m);
    transform({n,m,m}, c.p, rotation.p, basis.p, 1., orbital_precision());
  }

  void rotate_spin(const double* fa, const double* fb) {
    if (spin.restricted) natural_basis();
    project(basis.p, fa, rotation.p);
    project(basis.p, fb, rotation_b.p);
    if (spin.restricted && spin.beta && m > occ) {
      average_cv<<<(spin.beta*(m-occ)+255)/256, 256>>>(m, occ, spin.beta, rotation.p, rotation_b.p);
      check(cudaGetLastError());
    }
    diagonalize(m);
    diagonalize(m, true);
    product({n,m,m}, basis.p, rotation.p, c.p, orbital_precision());
    product({n,m,m}, basis.p, rotation_b.p, cb.p, orbital_precision());
    density(c.p, occ, da.p);
    density(cb.p, spin.beta, db.p);
    combine_density();
  }

 public:
  State(DFBackend& backend, int nao, int nmo, int occupied, int history, int setup, int iteration, SpinOptions spins)
      : df(backend), n(nao), m(nmo), occ(occupied), depth(history), nn(n*n),
        spin(spins), open(spin.beta >= 0),
        orbital_moduli(setup), iteration_moduli(iteration) {
    auto& traffic = device_traffic();
    const size_t before = traffic.live;
    check(cublasCreate(&blas.h));
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    const size_t allowance = df.scf_headroom() ? MemoryBudget{free, total}.available(1., df.scf_headroom()) : 0;
    const size_t budget = before + allowance;
    const size_t ld = size_t(depth) + 1;
    const size_t fixed = (size_t(nn)*(open ? 11 : 6) + ld*ld + n + ld + 2 + (open ? n+1 : 0)) * sizeof(double)
                       + (ld+1)*sizeof(int) + sizeof(SCFStep);
    if (fixed > allowance) throw runtime_error("Insufficient device budget for resident SCF");
    for (auto* buf : {&c, &d, &h, &s, &temp, &rotation}) buf->resize(nn);
    if (open) {
      for (auto* buf : {&cb, &da, &db, &basis, &rotation_b}) buf->resize(nn);
      eig_b.resize(n);
    }
    eig.resize(n);
    info.resize(1);
    dots.resize(open ? 3 : 2);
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
    const size_t pair = (open ? 3 : 2)*size_t(nn), grid = size_t(depth)*depth;
    const bool spill = room / pair < size_t(depth);
    if (depth > 1 && grid <= room && room - grid >= (spill ? pair : pair*depth))
      gram.resize(grid);
    if (spill && !gram.p) throw runtime_error("Insufficient device budget for one SCF history entry");
    const size_t slots = std::min(size_t(depth), (room - gram.count)/pair);
    resident = int(slots) - int(spill);
    focks.resize(slots * nn);
    if (open) focks_b.resize(slots * nn);
    errors.resize(slots * nn);
    if (spill) mapped.allocate(df, depth-resident, nn, open ? 3 : 2);
#ifdef BAGEL_GEMMUL8
    // Reserve the maximum sequential requirement, never one scratch
    // allocation per product. FP64 never queries GEMMul8.
    if (setup) {
      int device, ratio, major, minor;
      check(cudaGetDevice(&device));
      check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
      check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
      check(cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, device));
      const size_t limit = std::min(budget/100, budget - traffic.live);
      auto reserve = [&](size_t elements) {
        if (!elements || elements > (budget-traffic.live)/sizeof(double) || elements > 2147483647) return false;
        required = std::max(required, int(elements));
        return true;
      };
      if (10*major + minor >= 75 && ratio >= 16) {
        int sms;
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        plan_products(sms, limit, required);
        if (n == m && n >= 512)
          ozaki_orbitals = reserve(orbital_workspace(orbital_moduli, limit));
      }
    }
#endif
    work.resize(required);
    std::cout << "  CUDA_RESIDENT_SCF n=" << n << " m=" << m << " nocc=" << occ << " history=" << depth
              << " state_bytes=" << traffic.live - before << " orbital_moduli=" << orbital_precision()
              << " resident_history=" << resident << " mapped_bytes=" << (open ? 3 : 2)*mapped.elements*sizeof(double)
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
    if (open && !spin.restricted)
      check(cudaMemcpyAsync(basis.p, c.p, size_t(n)*m*sizeof(double), cudaMemcpyDeviceToDevice));
    rotate(k ? focks.p : h.p, 0.);
    if (open) {
      check(cudaMemcpyAsync(cb.p, c.p, size_t(n)*m*sizeof(double), cudaMemcpyDeviceToDevice));
      check(cudaMemcpyAsync(eig_b.p, eig.p, size_t(m)*sizeof(double), cudaMemcpyDeviceToDevice));
      density(cb.p, spin.beta, db.p);
      combine_density();
    }
    set_precision(iteration_moduli);
    initial_h2d = device_traffic().h2d;
    initial_d2h = device_traffic().d2h;
    return m;
  }

 private:
  void spin_residual(double* fa, double* fb, double* r) {
    df.spin_fock(d.p, c.p, occ, cb.p, spin.beta, h.p, fa, fb);
    spin_contractions += spin.beta ? 2 : 1;
    if (spin.restricted && !spin.beta)
      check(cudaMemsetAsync(fb, 0, size_t(nn) * sizeof(double)));
    // Keep the joint residual in the original full-density order.
    adaptive(residual, {n,n,n}, fa, da.p, temp.p);
    if (spin.beta) adaptive(residual, {n,n,n}, fb, db.p, temp.p, 1., 1.);
    adaptive(residual, {n,n,n}, temp.p, s.p, rotation.p);
    check(cublasDgeam(blas.h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, &one, rotation.p, n, &minus, rotation.p, n, r, n));
    check(cublasDgeam(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, &one, h.p, n, &one, fb, n, rotation_b.p, n));
  }

  SCFStep evaluate_density(double nuclear, double threshold) {
    auto f = focks.p + current_offset();
    auto r = errors.p + current_offset();
    if (open) spin_residual(f, focks_b.p + current_offset(), r);
    else if (split_residual) {
      // Preserve the low-rank RHF residual 2 [(F C)(S C)^T - transpose].
      // The residual slot can temporarily hold S C until the final subtraction.
      df.fock(d.p, c.p, occ, 1., h.p, nullptr, f, nullptr, MatrixLocation::Device);
      adaptive(residual, {n,occ,n}, s.p, c.p, r);
      adaptive(residual, {n,occ,n}, f, c.p, temp.p);
      adaptive(residual, {n,n,occ,CUBLAS_OP_N,CUBLAS_OP_T}, temp.p, r, rotation.p);
      const double minus_two = -2.;
      check(cublasDgeam(blas.h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, &two, rotation.p, n,
                        &minus_two, rotation.p, n, r, n));
      // When both shapes lose, restore the pipeline's concurrent S C.
      if (!residual.ozaki_calls) split_residual = false;
    } else {
      df.fock(d.p, c.p, occ, 1., h.p, s.p, f, r, MatrixLocation::Device);
      residual.fp64_calls += 3;
    }
    check(cublasDgeam(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, &one, h.p, n, &one, f, n, temp.p, n));
    check(cublasSetPointerMode(blas.h, CUBLAS_POINTER_MODE_DEVICE));
    check(cublasDdot(blas.h, nn, open ? da.p : d.p, 1, temp.p, 1, dots.p));
    if (open) check(cublasDdot(blas.h, nn, db.p, 1, rotation_b.p, 1, dots.p+2));
    check(cublasDdot(blas.h, nn, r, 1, r, 1, dots.p+1));
    check(cublasSetPointerMode(blas.h, CUBLAS_POINTER_MODE_HOST));
    summarize<<<1, 1>>>(dots.p, nuclear, nn, threshold, result.p, open);
    check(cudaGetLastError());
    SCFStep step;
    result.download(&step, 1);
    return step;
  }

 public:
  SCFStep evaluate(double nuclear, double threshold) override {
    SCFStep step = evaluate_density(nuclear, threshold);
    if (orbital_moduli && orbital_moduli < ozaki::Policy::correction) {
      ++fast_evaluations;
      // Leave a margin above the requested tolerance and the numerical
      // floor. Never accept a fast residual as the convergence check.
      if (step.residual <= std::max(100.*threshold, std::sqrt(DBL_EPSILON)) ||
          !std::isfinite(step.energy) || !std::isfinite(step.residual)) {
        // Recompute F and R at the same density. No earlier F/R pair
        // may enter the new DIIS system, including mapped history.
        count = slot = 0;
        set_precision(ozaki::Policy::correction);
        step = evaluate_density(nuclear, threshold);
        ++final_evaluations;
      }
    } else ++final_evaluations;
    if (!std::isfinite(step.energy) || !std::isfinite(step.residual))
      throw runtime_error("Nonfinite resident RHF energy or residual");
    return step;
  }

  void advance(double shift) override {
    if (open && advances++ < spin.diis_start) {
      rotate_spin(focks.p, focks_b.p);
      return;
    }
    count = std::min(count + 1, depth);
    if (gram.p)
      visit_history(errors.p, mapped.elements, [&](int first, int cols, const double* base) {
        check(cublasDgemv(blas.h, CUBLAS_OP_T, nn, cols, &one, base, nn, errors.p + current_offset(), 1,
                          &zero, gram.p + slot*depth + first, 1));
      });
    if (count == 1) {
      if (open) rotate_spin(focks.p, focks_b.p);
      else rotate(focks.p, shift);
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
      // Reuse old density buffers. ROHF still needs the total density for
      // its natural orbitals, but both spin densities are dead here.
      auto extrapolate = [&](const double* ring, size_t offset, double* dst) {
        visit_history(ring, offset, [&](int first, int cols, const double* base) {
          check(cublasDgemv(blas.h, CUBLAS_OP_N, nn, cols, &one, base, nn, weights.p + first, 1,
                            first ? &one : &zero, dst, 1));
        });
      };
      if (open) {
        extrapolate(focks.p, 0, da.p);
        extrapolate(focks_b.p, 2*mapped.elements, db.p);
        rotate_spin(da.p, db.p);
      } else {
        extrapolate(focks.p, 0, d.p);
        rotate(d.p, shift);
      }
    }
    save_history();
    slot = (slot + 1) % depth;
  }

  void download_fock(double* fock) override {
    const double* src = focks.p + current_offset();
    if (open) {
      // AVAS canonicalizes the doubly occupied and virtual blocks separately.
      const double half = 0.5;
      check(cublasDgeam(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, &half, src, n,
                       &half, focks_b.p + current_offset(), n, temp.p, n));
      src = temp.p;
    }
    check(cudaMemcpy(fock, src, nn*sizeof(double), cudaMemcpyDeviceToHost));
    device_traffic().d2h += nn*sizeof(double);
  }

  size_t spin_calls() const override { return spin_contractions; }

  double download_spin(double* beta, double* eigenvalues) override {
    if (!open) throw runtime_error("Spin download requires an open-shell SCF");
    cb.download(beta, size_t(n)*m);
    eig_b.download(eigenvalues, m);
    if (!spin.beta) return 0.;
    // Tr(Da S Db S)/4 = ||Ca_occ^T S Cb_occ||_F^2.
    check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, n, spin.beta, n, &one, s.p, n, cb.p, n,
                      &zero, temp.p, n));
    check(cublasDgemm(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, occ, spin.beta, n, &one, c.p, n, temp.p, n,
                      &zero, rotation.p, occ));
    double overlap;
    check(cublasDdot(blas.h, occ*spin.beta, rotation.p, 1, rotation.p, 1, &overlap));
    if (!std::isfinite(overlap)) throw runtime_error("Nonfinite spin overlap");
    return overlap;
  }

  void natural_orbitals(double* natural, double* negative_occupations) override {
    natural_basis();
    basis.download(natural, size_t(n)*m);
    eig.download(negative_occupations, m);
  }

  void download_rdms(int occupied, double* alpha, double* beta) override {
    if (!open || occupied < 1 || occupied > m) throw runtime_error("Invalid natural orbital rank");
    // P_sigma = (N^T S C_sigma,occ) (N^T S C_sigma,occ)^T for retained N.
    check(cublasDgemm(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, occupied, n, n, &one, basis.p, n, s.p, n,
                      &zero, temp.p, occupied));
    auto project_spin = [&](const double* coeff, int k, double* out) {
      const size_t size = size_t(occupied)*occupied;
      if (k) {
        check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, occupied, k, n, &one, temp.p, occupied,
                          coeff, n, &zero, rotation.p, occupied));
        check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_T, occupied, occupied, k, &one, rotation.p, occupied,
                          rotation.p, occupied, &zero, rotation_b.p, occupied));
      } else check(cudaMemsetAsync(rotation_b.p, 0, size*sizeof(double)));
      rotation_b.download(out, size);
    };
    project_spin(c.p, occ, alpha);
    project_spin(cb.p, spin.beta, beta);
  }

  void download(double* coefficients, double* eigenvalues, double* density) override {
    std::cout << "  CUDA_SCF_PRECISION fast_evaluations=" << fast_evaluations
              << " final_evaluations=" << final_evaluations << " final_moduli=" << orbital_moduli
              << " residual_moduli=" << (residual.ozaki_calls ? ozaki::Policy::correction : 0)
              << " residual_ozaki=" << residual.ozaki_calls << " residual_fp64=" << residual.fp64_calls
              << " natural_moduli=" << (natural.ozaki_calls ? ozaki::Policy::correction : 0)
              << " natural_ozaki=" << natural.ozaki_calls << " natural_fp64=" << natural.fp64_calls
              << " product_probes=" << residual.ozaki_probes + natural.ozaki_probes
              << " orbital_moduli=" << orbital_precision() << std::endl;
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
                                               int setup_moduli, int iteration_moduli, SpinOptions spin) {
#ifdef BAGEL_RESIDENT_SCF
  // The Pulay system and AO matrices both use signed 32-bit offsets.
  if (n <= 0 || n > 46340 || m > n || occ <= 0 || occ > m || history < 1 || history >= 46340 ||
      spin.beta < -1 || spin.beta > occ)
    throw runtime_error("Invalid resident HF dimensions");
  return std::unique_ptr<ResidentSCF>(new State(df, n, m, occ, history, setup_moduli, iteration_moduli, spin));
#else
  throw runtime_error("gpu.resident_scf needs a GEMMul8 build with cuSOLVER headers and library");
#endif
}
}  // namespace gpu
}  // namespace bagel
