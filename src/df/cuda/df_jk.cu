// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/df/cuda/df_jk.h>
#include <src/util/cuda/resources.h>
#include <src/df/cuda/cas_lease.h>
#include <src/df/cuda/metric_subspace.cuh>
#include <src/integral/cuda/device_basis.cuh>
#ifdef BAGEL_GEMMUL8
#include <gemmul8.hpp>
#include <src/gpu/packed_encode.cuh>
#endif
#include <atomic>
#include <cstring>
#include <future>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace bagel {
namespace gpu {
namespace rhf {
static thread_local Traffic& traffic = device_traffic();

// Column-major (aux, mu, nu) views. Only unpack the current auxiliary slab.
__global__ void expand(const double* src, int stride, int start, double* dst, int rows, int n, size_t first = 0) {
  size_t col = first + blockIdx.x;
  int i = col % n, j = col / n;
  size_t ij = triangle(max(i, j)) + min(i, j);
  for (int a = threadIdx.x; a < rows; a += blockDim.x)
    dst[size_t(blockIdx.x) * rows + a] = src[ij * stride + start + a];
}
__global__ void scatter(const double* src, double* dst, int n, int q, int first, int stop) {
  int i = blockIdx.x, j = first + blockIdx.y;
  if (i > j || j >= stop) return;
  size_t col = triangle(j) + i - triangle(first);
  for (int a = threadIdx.x; a < q; a += blockDim.x) {
    double v = src[col * q + a];
    dst[(size_t(j) * n + i) * q + a] = v;
    dst[(size_t(i) * n + j) * q + a] = v;
  }
}

#ifdef BAGEL_GEMMUL8
// Private kernel symbols keep the RHF and CASSCF builds independent.
#ifdef BAGEL_GEMMUL8_PACKED
namespace oz2 {
using bagel::gpu::oz2::encode;
using bagel::gpu::oz2::encoding_stride;
}
#endif
#include <src/gpu/ozaki2.cuh>
#include "pipeline.cuh"
#endif

class CudaDF final : public DFBackend {
  Settings cfg;
  Basis ao, aux;
  DeviceBasis device;
  Blas blas;
  int n, q;
  size_t budget, pairs, n2, raw_host_bytes = 0;
  Buffer<> metric_inv, L, slab, half, density, coeff, jmat, kmat, rho;
  vector<double> host;
  const double one = 1., zero = 0.;
  int panel = 0;
  bool left_only = false;
#ifdef BAGEL_GEMMUL8
  oz2::Ops ops;
  oz2::Pipeline pipe;
  bool retain = false, retain_planes = false;
  Buffer<> core_cache, overlap_cache;
  // Destroy/join before any of the objects borrowed by the worker.
  std::future<Traffic> pending;
#endif

  void apply_metric(const double* a, double* result, int cols) {
    check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, q, cols, q, &one, metric_inv.p, q, a, q, &zero, result, q));
  }
  void half_transform(const double* b, int rows, const double* c, int k, double* t, int ld) {
    // q x n times n x k, one product per external AO; same C for all.
    check(cublasDgemmStridedBatched(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, rows, k, n, &one, b, rows, size_t(rows) * n, c,
                                    n, 0, &zero, t, ld, size_t(ld) * k, n));
  }
  void exchange(const double* t, int rows, int k, double scale) {
    if (size_t(rows) * k > 2147483647) throw runtime_error("CUDA exchange dimension out of range");
    int dim = rows * k;
    check(cublasDsyrk(blas.h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n, dim, &scale, t, dim, &one, kmat.p, n));
  }
  void raw(int start, int rows, double* tmp) {
    integrals(ao, aux, device, 0, ao.shells.size(), start, rows, tmp);
    expand<<<n2, 128>>>(tmp, rows, 0, slab.p, rows, n);
    check(cudaGetLastError());
  }
  int next(int first) const {
    int end = first;
    for (auto& s : aux.shells) {
      if (s.offset < first) continue;
      int stop = s.offset + 2 * s.l + 1;
      if (stop - first > panel) break;
      end = stop;
    }
    if (end == first) throw runtime_error("CUDA DF slab cannot hold one auxiliary shell");
    return end;
  }
  void direct(int k, double scale, bool coulomb) {
    // Keep every auxiliary row for each occupied slice. Whitening individual
    // raw auxiliary panels independently would omit off-block metric terms.
    size_t fixed = q * size_t(q) + 5 * n2 + (pairs + n2) * panel;
    if (fixed >= budget) throw runtime_error("Insufficient direct workspace");
    int step = std::min<size_t>(k, (budget - fixed) / (2 * size_t(n) * q));
    if (!step) throw runtime_error("Insufficient memory for one occupied slice");
    Buffer<> tmp(pairs * panel), white(size_t(q) * n * step), work(q);
    half.resize(size_t(q) * n * step);
    slab.resize(n2 * panel);
    for (int i = 0; i < k; i += step) {
      const int width = std::min(k - i, step);
      for (int p = 0, stop; p < q; p = stop) {
        stop = next(p);
        int rows = stop - p;
        raw(p, rows, tmp.p);
        half_transform(slab.p, rows, coeff.p + size_t(i) * n, width, half.p + p, q);
        if (coulomb && !i)
          check(cublasDgemv(blas.h, CUBLAS_OP_N, rows, n2, &one, slab.p, rows, density.p, 1, &zero, rho.p + p, 1));
      }
      apply_metric(half.p, white.p, n * width);
      exchange(white.p, q, width, scale);
    }
    if (!coulomb) return;
    apply_metric(rho.p, work.p, 1);
    apply_metric(work.p, rho.p, 1);
    for (int p = 0, stop; p < q; p = stop) {
      stop = next(p);
      raw(p, stop - p, tmp.p);
      check(cublasDgemv(blas.h, CUBLAS_OP_T, stop - p, n2, &one, slab.p, stop - p, rho.p + p, 1, &one, jmat.p, 1));
    }
  }

 public:
  CudaDF(const Settings& s, const Basis& a, const Basis& b)
      : cfg(s), ao(a), aux(b), n(a.n), q(b.n), pairs(triangle(n)), n2(size_t(n) * n) {
    if (n <= 0 || q <= 0 || !(cfg.fraction > 0 && cfg.fraction <= 1) || n2 > 2147483647)
      throw runtime_error("Invalid memory_fraction or CUDA DF dimensions");
    traffic = Traffic{};
    check(cudaSetDevice(cfg.device));
    check(cublasCreate(&blas.h));
    device.init(ao, cfg.profile);
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    // The basis has already been uploaded. Later storage plans debit the
    // aggregate budget for those bytes, so include them exactly once here.
    const size_t remaining = MemoryBudget{free,total}.remaining(cfg.fraction,traffic.live);
    if (!remaining) throw runtime_error("Insufficient CUDA DF memory budget");
    budget = (traffic.live + remaining) / sizeof(double);
    if (budget < 2 * size_t(q) * q + 5 * n2 + 10 * (n2 + pairs) + 2 * size_t(n) * q)
      throw runtime_error("Insufficient CUDA DF memory budget");
    if (cfg.ozaki2() || cfg.pipeline) {
#ifdef BAGEL_GEMMUL8
      if (q > 65535) throw runtime_error("Too many auxiliary functions for CUDA DF panels");
      ops.w = ops.h = ops.k = cfg.setup_moduli;
      ops.limit = budget * sizeof(double);
      pipe.native_whitening = pipe.native_exchange = !cfg.ozaki2();
#else
      throw runtime_error("gpu.pipeline requires a CUDA build with GEMMul8");
#endif
    }
    cout_info();
  }
  void cout_info() {
    std::cout << (cfg.open_shell ? "  CUDA DF-OpenHF" : "  CUDA DF-RHF")
              << " device=" << cfg.device << " n=" << n << " aux=" << q << " budget_bytes=" << budget * 8
              << std::endl;
  }
  size_t budget_bytes() const override { return budget * sizeof(double); }
  size_t scf_host_budget() const override { return cfg.host_budget; }
  void reserve_scf_host(size_t bytes) override {
    if (bytes > cfg.host_budget) throw runtime_error("SCF history exceeds host budget");
    cfg.host_budget -= bytes;
  }
  size_t scf_headroom() const override {
    // Mirror the smallest legal streamed DF plan. Leave space for one
    // full shell row, whitening scratch and the two one-plane stages.
    const size_t row = largest_shell_row(ao);
    const size_t planes = cfg.storage == Storage::Packed ? q : 2;
    const size_t fixed = sizeof(double)*(4*size_t(q)*q + 2*row*q + 10*n2 + planes*(pairs+1))
                         + sizeof(int)*(n2+2*pairs+1);
    const size_t reserve = traffic.live + fixed + (size_t(128)<<20) + 26*n2;
    return budget_bytes() - std::min(budget_bytes(), reserve);
  }
  bool retain_for_cas(int closed, int active) override {
    return retain_df(cas_df_min_bytes(q,n,closed,active),true);
  }
  bool retain_raw(size_t workspace_bytes) override {
    return !left_only && retain_df(workspace_bytes,false);
  }
  bool retain_df(size_t need, bool allow_planes) {
#ifdef BAGEL_GEMMUL8
    if ((left_only && !pipe.weights.p) || !has_raw_triangle()) return false;
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    // The raw triangle survives both stages. Release SCF state before
    // initializing CAS. Count its peak independently of the CAS peak.
    const size_t metric = size_t(q)*q*sizeof(double);
    const size_t raw = pairs*q*sizeof(double);
    // Spectral whitening overwrites the raw triangle. Its packed RHF
    // planes and left projector can both be released before CAS starts.
    const size_t keep = left_only ? raw : raw + metric;
    const size_t planes = (pairs+1)*q*sizeof(double) + n2*sizeof(int);
    const size_t limit = traffic.live + MemoryBudget{free,total}.remaining(1.,traffic.live,budget_bytes());
    if (traffic.live>budget_bytes()) return false;
    if (limit <= keep || need > limit - keep) return false;
    // The compressed RHF planes are optional. When both representations
    // cannot coexist with the CAS workspace, retain just the triangle and
    // its metric. ResidentCasDF whitens once and reuses the raw triangle
    // at every macro iteration without staging it through host memory.
    retain_planes = allow_planes && !left_only && planes <= limit - keep - need;
    retain = true;
    pipe.retain = true;
    return true;
#else
    return false;
#endif
  }
  CasDFLease release_cas() override {
#ifdef BAGEL_GEMMUL8
    if (!retain || L.count != q*pairs || (!left_only && metric_inv.count != size_t(q)*q))
      throw std::logic_error("Incomplete RHF DF handoff");
    struct Root { Buffer<> raw, metric; };
    struct Planes { Buffer<> packed; Buffer<int> map; };
    // Transfer allocations, keeping device_traffic() accounting until the
    // last owner is destroyed on the same rank and thread.
    auto transfer = [](auto& src, auto& dst) {
      std::swap(src.p,dst.p);
      std::swap(src.count,dst.count);
    };
    CasDFLease lease;
    auto base = std::make_shared<Root>();
    transfer(L,base->raw);
    if (!left_only) transfer(metric_inv,base->metric);
    lease.whitened=left_only;
    lease.owner=base;
    lease.raw=base->raw.p;
    lease.metric=base->metric.p;
    lease.device=cfg.device;
    lease.q=q;
    lease.n=n;
    if (retain_planes && pipe.resident == q) {
      auto planes=std::make_shared<Planes>();
      transfer(pipe.packed,planes->packed);
      transfer(pipe.map,planes->map);
      lease.packed_owner=planes;
      lease.packed=planes->packed.p;
      lease.map=planes->map.p;
      lease.stride=pipe.stride;
    }
    if (cfg.profile)
      std::cout << "  CUDA_HANDOFF raw_bytes=" << base->raw.count*sizeof(double)
                << " reuse_whitened=" << (lease.whitened || bool(lease.packed))
                << " raw_host_bytes=" << raw_host_bytes << std::endl;
    return lease;
#else
    throw std::logic_error("No RHF DF pipeline");
#endif
  }
  void download_metric(double* dst) override {
    if (left_only) throw runtime_error("Cannot export a left whitener as a symmetric inverse half");
    metric_inv.download(dst, size_t(q) * q);
  }
  void exchange_precision(int moduli) override {
#ifdef BAGEL_GEMMUL8
    // The occupied rank need not change across a precision transition.
    // Force replanning even then and discard all old coefficient scales.
    if (cfg.pipeline && cfg.ozaki2() && ops.h != moduli) {
      pipe.rank = 0;
      pipe.scaled = false;
      pipe.exponents.clear();
      ops.h = ops.k = moduli;
    }
#endif
  }
  bool has_raw_triangle() const override {
#ifdef BAGEL_GEMMUL8
    return cfg.pipeline && pending.valid() && L.count == pairs * q;
#else
    return false;
#endif
  }
  bool export_raw(double* dst) override {
    if (!has_raw_triangle()) return false;
    wait_for_prefetch();
    // The packed triangle is still unwhitened. Expand bounded batches of
    // AO pairs directly into the existing single-rank DF block on the host.
    size_t free, total;
    int l2, block, grid;
    check(cudaMemGetInfo(&free, &total));
    check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, cfg.device));
    check(cudaOccupancyMaxPotentialBlockSize(&grid, &block, expand));
    const size_t available = budget_bytes() - std::min(budget_bytes(), traffic.live);
    const size_t bytes = size_t(q) * sizeof(double);
    const size_t cols = std::min({n2, std::min(free, available) / bytes, std::max(size_t(grid), l2 / bytes)});
    if (!cols) return false;
    Buffer<> panel(cols * q);
    const auto start = Clock::now();
    for (size_t first = 0; first < n2; first += cols) {
      size_t count = std::min(n2 - first, cols);
      expand<<<count, block>>>(L.p, q, 0, panel.p, q, n, first);
      check(cudaGetLastError());
      panel.download(dst + first * q, count * q);
    }
    raw_host_bytes = n2 * bytes;
    if (cfg.profile)
      std::cout << "  CUDA_DF_EXPORT pairs=" << pairs << " cols=" << cols << " bytes=" << n2 * bytes
                << " seconds=" << std::chrono::duration<double>(Clock::now() - start).count() << std::endl;
    return true;
  }
  void prefetch() override {
#ifdef BAGEL_GEMMUL8
    // Keep the full raw triangle only when it fits alongside all whitened planes.
    if (!cfg.pipeline) return;
    const size_t tile = largest_shell_row(ao);
    // Count the inverse once whether it was computed before the prefetch
    // on the device or will be uploaded after the host eigensolve.
    const size_t reserved = traffic.live - metric_inv.count * sizeof(double);
    if (reserved >= ops.limit || size_t(q) * q * sizeof(double) >= ops.limit - reserved)
      throw runtime_error("Insufficient CUDA memory after reserving SCF state");
    if (reserved / sizeof(double) + 2 * pairs * q + 3 * tile * q + 4 * size_t(q) * q + 12 * n2 + (size_t(12) << 20) > budget) {
      if (cfg.storage == Storage::Stream) return;
      // The worker has its own thread-local tracker. Reserve the main
      // thread's device buffers and metric before planning the raw panels.
      size_t limit = ops.limit - reserved - size_t(q) * q * sizeof(double);
      pending = std::async(std::launch::async, [this, limit] {
        check(cudaSetDevice(cfg.device));
        pipe.prefetch_in_place(cfg, ao, aux, device, limit);
        check(cudaDeviceSynchronize());
        return traffic;
      });
      return;
    }
    L.resize(pairs * q);
    pending = std::async(std::launch::async, [this] {
      check(cudaSetDevice(cfg.device));
      integrals(ao, aux, device, 0, ao.shells.size(), 0, q, L.p);
      check(cudaDeviceSynchronize());
      return traffic;
    });
#endif
  }
  void wait_for_prefetch() override {
#ifdef BAGEL_GEMMUL8
    if (pending.valid()) {
      auto extra = pending.get();
      traffic.peak = std::max(traffic.peak, traffic.live + extra.peak);
      // A streamed prefetch transfers the packed buffers to this thread.
      traffic.live += extra.live;
      traffic.h2d += extra.h2d;
      traffic.d2h += extra.d2h;
    }
#endif
  }
  void raw_metric(double* mat) {
    Basis b = aux;
    b.shells.push_back({{0, 0, 0}, 0., 0, 0, int(b.primitives.size()), 1});
    b.primitives.push_back({0., 1.});
    DeviceBasis db;
    db.init(b, cfg.profile);
    integrals(b, aux, db, 0, aux.shells.size(), 0, q, mat, true);
  }
  void metric(double* v) override {
    Buffer<> mat(size_t(q) * q);
    raw_metric(mat.p);
    mat.download(v, mat.count);
    for (int j = 0; j < q; j++)
      for (int i = 0; i < j; i++) v[i + size_t(j) * q] = v[j + size_t(i) * q];
  }
  void inverse_metric(const double* raw, MetricInverse method, double threshold, bool async) override {
#ifdef BAGEL_METRIC_SOLVER
    auto start = Clock::now();
    left_only = left_whitener_only(method);
    if (left_only && !cfg.pipeline) throw runtime_error("Left whitening requires the DF pipeline");
    const size_t qq = size_t(q) * q;
    if (traffic.live > budget_bytes() || qq > (budget_bytes() - traffic.live) / (2 * sizeof(double)))
      throw runtime_error("Insufficient CUDA storage for metric inversion");
    metric_inv.resize(qq);
#ifdef BAGEL_GEMMUL8
    if (left_only) {
      pipe.weights.resize(q);
      ops.w = cfg.setup_moduli;
    }
    if (async) {
      const size_t limit = budget_bytes() - traffic.live;
      pending = std::async(std::launch::async, [this, raw, method, threshold, limit, start] {
        check(cudaSetDevice(cfg.device));
        solve_metric(raw, method, threshold, limit, start);
        return traffic;
      });
      return;
    }
#endif
    solve_metric(raw, method, threshold, budget_bytes(), start);
#else
    throw runtime_error("CUDA metric inversion requires a build with cuSOLVER");
#endif
  }
#ifdef BAGEL_METRIC_SOLVER
  void solve_metric(const double* raw, MetricInverse method, double threshold, size_t limit, Clock::time_point start) {
    const size_t qq = size_t(q) * q;
    Buffer<> vectors(qq);
    if (raw)
      vectors.upload(raw, qq);
    else
      raw_metric(vectors.p);
    Buffer<> original;
    if (left_whitener_only(method)) {
      // Both solvers overwrite J. Retain the original lower triangle for
      // the residual and for any retry through the spectral solver.
      if (traffic.live > limit || qq*sizeof(double) > limit-traffic.live)
        throw runtime_error("Insufficient GPU memory for the original Coulomb metric");
      original.resize(qq);
      check(cudaMemcpy(original.p, vectors.p, qq*sizeof(double), cudaMemcpyDeviceToDevice));
      coulomb::complete_upper<<<dim3((q+31)/32, (q+31)/32), dim3(32,8)>>>(original.p, q);
      check(cudaGetLastError());
    }
#ifdef BAGEL_GEMMUL8
    if (method == MetricInverse::Cholesky) {
      const auto ready = Clock::now();
      oz2::Ops product;
      product.limit = limit;
      const auto result = coulomb::try_cholesky(blas.h, q, threshold, vectors, original,
                                                 metric_inv, pipe.weights, product);
      if (!result.fallback) {
        std::ostringstream msg;
        msg << std::setprecision(17)
            << "  CUDA_CHOLESKY correction_moduli=" << product.w << " steps=" << result.steps
            << " initial=" << result.initial << " final=" << result.final << " rank=" << q
            << " n=" << q << " cutoff=" << threshold << " whitening_moduli=" << ops.w
            << " lower_bound=" << result.lower_bound << " margin=" << result.margin;
        std::cout << msg.str() << std::endl;
        if (cfg.profile) {
          const auto end = Clock::now();
          std::ostringstream metric;
          metric << std::setprecision(17) << "  CUDA_METRIC source=" << (raw ? "cpu" : "cuda")
                 << " method=cholesky moduli=" << ops.w << " n=" << q << " cutoff=" << threshold
                 << " removed=0 lower_bound=" << result.lower_bound
                 << " setup_s=" << std::chrono::duration<double>(ready-start).count()
                 << " factor_s=" << std::chrono::duration<double>(result.factorized-ready).count()
                 << " restore_s=" << std::chrono::duration<double>(end-result.factorized).count()
                 << " total_s=" << std::chrono::duration<double>(end-start).count();
          std::cout << metric.str() << std::endl;
        }
        return;
      }
      std::cout << "  CUDA_CHOLESKY_FALLBACK reason=" << result.fallback << std::endl;
      check(cudaMemcpy(vectors.p, original.p, qq*sizeof(double), cudaMemcpyDeviceToDevice));
      method = MetricInverse::Spectral;
    }
#endif
    coulomb::InverseHalf solve(blas.h, q, method, vectors.p, limit);
    vector<double> eig;
    auto ready = Clock::now();
    solve.diagonalize(vectors.p, eig);
    auto factorized = Clock::now();
    const int removed = std::upper_bound(eig.begin(), eig.end(), threshold) - eig.begin();
    if (removed == q) throw runtime_error("No Coulomb eigenvalues above cutoff");
    if (removed) {
      std::ostringstream msg;
      msg << "  CUDA metric discarded " << removed << " / " << q
          << " directions at cutoff " << threshold << " (experimental GPU projector)";
      std::cout << msg.str() << std::endl;
    }
    if (method == MetricInverse::Spectral) {
#ifdef BAGEL_GEMMUL8
      oz2::Ops product;
      product.limit = limit;
      const auto result = coulomb::refine_spectral(blas.h, solve, q, q-removed, threshold, vectors,
                                                   original, metric_inv, pipe.weights, product);
      std::ostringstream msg;
      msg << "  CUDA_SPECTRAL correction_moduli=" << product.w << " steps=" << result.steps
          << " initial=" << result.initial << " final=" << result.final << " rank=" << q-removed
          << " n=" << q << " cutoff=" << threshold << " whitening_moduli=" << ops.w;
      std::cout << msg.str() << std::endl;
#else
      throw runtime_error("Spectral whitening requires GEMMul8");
#endif
    } else {
      solve.scale(vectors.p, threshold);
      solve.reconstruct(vectors.p, metric_inv.p);
    }
    if (cfg.profile) {
      check(cudaStreamSynchronize(nullptr));
      auto end = Clock::now();
      std::ostringstream msg;
      msg << "  CUDA_METRIC source=" << (raw ? "cpu" : "cuda")
          << " method=" << (method == MetricInverse::Spectral ? "spectral" : "fp64")
          << " moduli=" << (method == MetricInverse::FP64 ? 0 : cfg.setup_moduli)
          << " n=" << q << " cutoff=" << threshold << " removed=" << removed
          << " last_removed=" << (removed ? eig[removed-1] : 0.) << " first_kept=" << eig[removed]
          << " setup_s=" << std::chrono::duration<double>(ready - start).count()
          << " eig_s=" << std::chrono::duration<double>(factorized - ready).count()
          << " restore_s=" << std::chrono::duration<double>(end - factorized).count()
          << " total_s=" << std::chrono::duration<double>(end - start).count();
      std::cout << msg.str() << std::endl;
    }
  }
#endif
  void prepare(const double* m, const double* raw_cpu, const double* reference) override {
    const size_t qq = size_t(q) * q;
    if (m) metric_inv.upload(m, qq);
    if (metric_inv.count != qq) throw runtime_error("Missing inverse Coulomb metric");
    if (!raw_cpu) {
      for (auto& s : ao.shells)
        if (s.l > primary_lmax) throw runtime_error("CUDA ERI supports primary s through g; use gpu.integrals=false");
      for (auto& s : aux.shells)
        if (s.l > auxiliary_lmax) throw runtime_error("CUDA ERI supports auxiliary s through i; use gpu.integrals=false");
    }
#ifdef BAGEL_GEMMUL8
    if (cfg.ozaki2()) {
      std::cout << "  CUDA Ozaki II GEMMul8 " << GEMMUL8_VERSION_STRING << " moduli="
                << (pipe.native_whitening ? 0 : ops.w) << "/" << ops.h << "/" << ops.k << std::endl;
    }
    if (cfg.pipeline) {
      wait_for_prefetch();
      if (pipe.native_exchange)
        std::cout << "  CUDA_NATIVE_DF whitening=dgemm coulomb=dgemv half=dgemm exchange=dsyrk" << std::endl;
      pipe.prepare(cfg, ao, aux, device, blas.h, ops, metric_inv, L);
      return;
    }
#endif
    size_t aux_shell = 0;
    for (const auto& s : aux.shells) aux_shell = std::max(aux_shell, size_t(2*s.l+1));
    const auto plan = plan_storage(cfg.storage, n, q, budget, cfg.host_budget, raw_cpu != nullptr, cfg.ozaki2(),
                                   largest_shell_row(ao), aux_shell);
    cfg.storage = plan.mode;
    std::cout << "  CUDA df_storage=" << storage_name(plan.mode)
              << " integrals=" << (raw_cpu ? "cpu" : "cuda") << std::endl;
    const bool direct_mode = plan.mode == Storage::Direct;
    const bool dense = plan.mode == Storage::Dense, stream = plan.mode == Storage::Stream;
    panel = plan.panel;
    if (direct_mode && !reference) return;
    if (stream) host.resize(plan.host);
    else L.resize(plan.device);
    const size_t max_cols = plan.columns;
    Buffer<> buf(q * max_cols), white(q * max_cols);
    vector<double> cpu;
    Norms norms;
    if (raw_cpu || reference) cpu.resize(q * max_cols);
    for (size_t start = 0, end; start < ao.shells.size(); start = end) {
      int first = ao.shells[start].offset, stop = first;
      for (end = start; end < ao.shells.size(); ++end) {
        const auto& s = ao.shells[end];
        int last = s.offset + 2 * s.l + 1;
        if (triangle(last) - triangle(first) > max_cols) break;
        stop = last;
      }
      if (end == start) throw runtime_error("Insufficient memory for AO row");
      size_t offset = triangle(first), cols = triangle(stop) - offset;
      if (raw_cpu) {
        for (int j = first; j < stop; ++j)
          std::copy_n(raw_cpu + size_t(j) * n * q, size_t(j + 1) * q, cpu.data() + (triangle(j) - offset) * q);
        buf.upload(cpu.data(), cols * q);
      } else
        integrals(ao, aux, device, start, end, 0, q, buf.p);
      if (reference) {
        buf.download(cpu.data(), cols * q);
        for (int j = first; j < stop; ++j) {
          auto ref = reference + size_t(j) * n * q;
          auto gpu = cpu.data() + (triangle(j) - offset) * q;
          for (size_t t = 0; t < size_t(j + 1) * q; ++t) norms.add(gpu[t], ref[t], t < size_t(j) * q ? 2 : 1);
        }
        if (direct_mode) continue;
      }
#ifdef BAGEL_GEMMUL8
      if (cfg.ozaki2())
        ops.whiten(blas.h, false, q, cols, metric_inv.p, buf.p, white.p);
      else
#endif
        apply_metric(buf.p, white.p, cols);
      if (stream)
        white.download(host.data() + offset * q, cols * q);
      else if (dense) {
#ifdef BAGEL_GEMMUL8
        if (cfg.ozaki2())
          oz2::unpack<<<dim3((stop + 31) / 32, stop - first, (q + 31) / 32), dim3(32, 8)>>>(white.p, L.p, n, q,
                                                                                            first);
        else
#endif
          scatter<<<dim3(stop, stop - first), 128>>>(white.p, L.p, n, q, first, stop);
        check(cudaGetLastError());
      } else
        check(cudaMemcpy(L.p + offset * q, white.p, cols * q * 8, cudaMemcpyDeviceToDevice));
    }
#ifdef BAGEL_GEMMUL8
    if (cfg.ozaki2()) {
      oz2::mirror<<<dim3((n + 31) / 32, (n + 31) / 32, q), dim3(32, 8)>>>(L.p, n);
      check(cudaGetLastError());
    }
#endif
    check(cudaDeviceSynchronize());
    if (reference) norms.report("3c");
#ifdef BAGEL_GEMMUL8
    if (cfg.ozaki2()) ops.work.clear();
#endif
  }
  void jk(const double* d, const double* c, int k, double scale, double* j, double* x) override {
    if (cfg.pipeline || !x || bool(d) != bool(j) || (!j && cfg.ozaki2()))
      throw runtime_error("Invalid CUDA J/K output");
    contract(d, c, k, scale, {j, x}, {});
  }
  void fock(const double* d, const double* c, int k, double scale, const double* core, const double* overlap,
            double* f, double* residual, MatrixLocation location) override {
    if (!cfg.pipeline || !core || !f || bool(overlap) != bool(residual))
      throw runtime_error("Invalid CUDA pipeline Fock output");
    contract(d, c, k, scale, {}, {core, overlap, f, residual, location});
  }
  void spin_fock(const double* d, const double* ca, int na, const double* cb, int nb,
                 const double* core, double* fa, double* fb) override {
    if (!cfg.pipeline || !d || !core || !fa || !fb || fa == fb || na < nb || nb < 0 || (nb && !cb))
      throw runtime_error("Invalid CUDA open-shell pipeline Fock request");
    contract(d, ca, na, 1., {}, {core, nullptr, fa, nullptr, MatrixLocation::Device, cb, nb, fb});
  }

 private:
  struct JKMatrices { double *j, *x; };
  struct FockMatrices {
    const double *core, *overlap;
    double *fock, *residual;
    MatrixLocation location;
    const double* cb = nullptr;
    int nb = 0;
    double* fb = nullptr;
  };
  void contract(const double* d, const double* c, int k, double scale, JKMatrices jk, FockMatrices f) {
    if (k <= 0 || k > n || !c || (!d && cfg.pipeline)) throw runtime_error("Invalid CUDA HF contraction");
    auto t = Clock::now();
    const bool on_device = f.location == MatrixLocation::Device;
    const bool reuse_half = !cfg.open_shell && cfg.ozaki2() && scale == 1.;
    if (!on_device) {
      coeff.upload(c, size_t(n) * k);
      if (reuse_half && !cfg.pipeline) density.resize(n2);
      else if (d) density.upload(d, n2);
    }
    jmat.resize(n2);
    kmat.resize(n2);
    rho.resize(q);
    if (d) check(cudaMemset(jmat.p, 0, n2 * 8));
    check(cudaMemset(kmat.p, 0, n2 * 8));
#ifdef BAGEL_GEMMUL8
    if (cfg.pipeline) {
      if (on_device) {
        panel = pipe.build(blas.h, ops, c, k, scale, d, jmat.p, kmat.p, rho.p,
                           f.core, f.fock, f.overlap, f.residual, f.cb, f.nb, f.fb);
      } else {
        // Cache immutable inputs. Fold the density before reusing it for F.
        if (!core_cache.p) core_cache.upload(f.core, n2);
        if (f.overlap && !overlap_cache.p) overlap_cache.upload(f.overlap, n2);
        panel = pipe.build(blas.h, ops, coeff.p, k, scale, density.p, jmat.p, kmat.p, rho.p,
                           core_cache.p, density.p, f.overlap ? overlap_cache.p : nullptr, nullptr);
        if (f.residual) pipe.dense.download(f.residual, n2);
        density.download(f.fock, n2);
      }
    } else
#endif
    if (cfg.storage == Storage::Direct)
      direct(k, scale, d != nullptr);
    else {
      const bool dense = cfg.storage == Storage::Dense, stream = !host.empty();
      // The dense path only needs space for the occupied half transform.
      if (dense) panel = std::min<size_t>(q, (budget - L.count - metric_inv.count - 5 * n2) / (size_t(k) * n));
      if (!panel) throw runtime_error("Insufficient CUDA memory for an occupied panel");
      if (!dense) slab.resize(size_t(panel) * n2);
      if (cfg.ozaki2() &&
          (panel != q || size_t(q) * k > 2147483647 || size_t(q) * n > 2147483647 || size_t(131072) * k > 2147483647))
        throw runtime_error("gpu.ozaki2 requires a full dense panel with 32-bit BLAS dimensions");
      half.resize(size_t(panel) * k * n);
      Buffer<> buf;
      if (stream) buf.resize(pairs * panel);
      for (int p = 0; p < q; p += panel) {
        int rows = std::min(panel, q - p);
        const double* b = L.p;
        if (!dense) {
          if (stream) {
            check(cudaMemcpy2D(buf.p, rows * 8, host.data() + p, q * 8, rows * 8, pairs, cudaMemcpyHostToDevice));
            traffic.h2d += pairs * rows * sizeof(double);
          }
          expand<<<n2, 128>>>(stream ? buf.p : L.p, stream ? rows : q, stream ? 0 : p, slab.p, rows, n);
          check(cudaGetLastError());
          b = slab.p;
        }
        // Dense panels use the physical leading dimension of the full tensor.
        int ld = dense ? q : rows;
        if (dense) b += p;
#ifdef BAGEL_GEMMUL8
        if (cfg.ozaki2()) {
          ops.transform(blas.h, q, n, k, b, coeff.p, half.p);
          ops.gram(blas.h, n, q * k, half.p, kmat.p, scale);
          // D = 2 C C^T only for the occupied closed-shell steps. The
          // atomic guess must use the original fractional density.
          if (reuse_half) {
            const double two = 2.;
            check(cublasDgeam(blas.h, CUBLAS_OP_T, CUBLAS_OP_T, k, n, &two, coeff.p, n, &zero, coeff.p, n, density.p,
                              k));
            check(cublasDgemv(blas.h, CUBLAS_OP_N, q, n * k, &one, half.p, q, density.p, 1, &zero, rho.p, 1));
          } else
            check(cublasDgemv(blas.h, CUBLAS_OP_T, n2, q, &one, b, n2, density.p, 1, &zero, rho.p, 1));
          check(cublasDgemv(blas.h, CUBLAS_OP_N, n2, q, &one, b, n2, rho.p, 1, &zero, jmat.p, 1));
          continue;
        }
#endif
        check(cublasDgemmStridedBatched(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, rows, k, n, &one, b, ld, size_t(ld) * n,
                                        coeff.p, n, 0, &zero, half.p, rows, size_t(rows) * k, n));
        exchange(half.p, rows, k, scale);
        if (!d) continue;
        check(cublasDgemv(blas.h, CUBLAS_OP_N, rows, n2, &one, b, ld, density.p, 1, &zero, rho.p, 1));
        check(cublasDgemv(blas.h, CUBLAS_OP_T, rows, n2, &one, b, ld, rho.p, 1, &one, jmat.p, 1));
      }
    }
    if (!cfg.pipeline) {
      if (jk.j) jmat.download(jk.j, n2);
      kmat.download(jk.x, n2);
      for (int col = 0; col < n; ++col)
        for (int row = 0; row < col; ++row) jk.x[row + col * n] = jk.x[col + row * n];
    }
    if (cfg.profile) {
      if (on_device) check(cudaStreamSynchronize(nullptr));
      std::ostringstream msg;
      msg << "  CUDA_JK seconds=" << std::chrono::duration<double>(Clock::now() - t).count() << " rank=" << k
          << " coulomb=" << bool(d) << " aux_tile=" << panel << " peak_df_bytes=" << traffic.peak << " h2d_total=" << traffic.h2d
          << " d2h_total=" << traffic.d2h;
      // Both spins use the same panel traversal. Count its elapsed time once.
      if (f.nb)
        msg << " shared=1\n  CUDA_JK rank=" << f.nb << " coulomb=0 aux_tile=" << panel << " shared=1";
      std::cout << msg.str() << std::endl;
    }
  }
};

}  // namespace rhf

std::unique_ptr<DFBackend> make_df_backend(const Settings& opt, const Basis& ao, const Basis& aux) {
  return std::unique_ptr<DFBackend>(new rhf::CudaDF(opt, ao, aux));
}
}  // namespace gpu
}  // namespace bagel
