// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/df/cuda/df_jk.h>
#include <src/df/cuda/metric.cuh>
#include <src/df/cuda/metric_subspace.cuh>
#include <src/integral/cuda/device_basis.cuh>
#ifdef BAGEL_GEMMUL8
#include <gemmul8.hpp>
#include <src/gpu/packed_encode.cuh>
#include <src/gpu/rhf_half.cuh>
#include <src/gpu/rhf_gram.cuh>
#endif
#include <atomic>
#include <cstring>
#include <future>
#include <iostream>
#include <sstream>

namespace bagel {
namespace gpu {
namespace rhf {
static thread_local Traffic& traffic = device_traffic();

// Column-major (aux, mu, nu) views. Only unpack the current auxiliary slab.
__global__ void expand(const double* src, int stride, int start, double* dst, int rows, int n) {
  size_t col = blockIdx.x;
  int i = col % n, j = col / n;
  size_t ij = triangle(max(i, j)) + min(i, j);
  for (int a = threadIdx.x; a < rows; a += blockDim.x) dst[col * rows + a] = src[ij * stride + start + a];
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
  size_t budget, pairs, n2;
  Buffer<> metric_inv, L, slab, half, density, coeff, jmat, kmat, rho;
  vector<double> host;
  const double one = 1., zero = 0.;
  int panel = 0;
#ifdef BAGEL_GEMMUL8
  oz2::Ops ops;
  oz2::Pipeline pipe;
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
  void direct(int k, double scale) {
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
        if (!i)
          check(cublasDgemv(blas.h, CUBLAS_OP_N, rows, n2, &one, slab.p, rows, density.p, 1, &zero, rho.p + p, 1));
      }
      apply_metric(half.p, white.p, n * width);
      exchange(white.p, q, width, scale);
    }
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
    device.init(ao);
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    budget = size_t(free * cfg.fraction) / sizeof(double);
    if (budget < 2 * size_t(q) * q + 5 * n2 + 10 * (n2 + pairs) + 2 * size_t(n) * q)
      throw runtime_error("Insufficient CUDA DF memory budget");
    if (cfg.ozaki2) {
#ifdef BAGEL_GEMMUL8
      if (q > 65535) throw runtime_error("Too many auxiliary functions for Ozaki II dense storage");
      if (cfg.exchange_moduli < 12 || cfg.exchange_moduli > 20)
        throw runtime_error("gpu.ozaki2_exchange_moduli must be between 12 and 20");
      ops.h = ops.k = cfg.exchange_moduli;
      ops.limit = budget * sizeof(double);
      std::cout << "  CUDA Ozaki II GEMMul8 " << GEMMUL8_VERSION_STRING << " moduli=" << ops.w << "/" << ops.h << "/"
                << ops.k << std::endl;
#else
      throw runtime_error("gpu.ozaki2 requires a CUDA build with GEMMul8");
#endif
    }
    cout_info();
  }
  void cout_info() {
    std::cout << "  CUDA DF-RHF device=" << cfg.device << " n=" << n << " aux=" << q << " budget_bytes=" << budget * 8
              << std::endl;
  }
  size_t budget_bytes() const override { return budget * sizeof(double); }
  void prefetch() override {
#ifdef BAGEL_GEMMUL8
    // Keep the full raw triangle only when it fits alongside all whitened planes.
    const size_t tile = std::min<size_t>(pairs, std::max(8192, 5 * n));
    if (!cfg.pipeline) return;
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
    db.init(b);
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
    const size_t qq = size_t(q) * q;
    if (traffic.live > budget_bytes() || qq > (budget_bytes() - traffic.live) / (2 * sizeof(double)))
      throw runtime_error("Insufficient CUDA storage for metric inversion");
    metric_inv.resize(qq);
#ifdef BAGEL_GEMMUL8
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
    if (method == MetricInverse::ProjectedCholesky) {
      if (!cfg.pipeline) throw runtime_error("Projected Cholesky needs the DF whitening pipeline");
#ifdef BAGEL_METRIC_CHOLESKY
      if (coulomb::projected_cholesky(blas.h, q, threshold, vectors.p, metric_inv.p, limit, cfg.profile,
                                      raw != nullptr, start)) return;
      std::cout << "  CUDA projected Cholesky rejected, using full ozaki2_gemm metric" << std::endl;
      method = MetricInverse::Ozaki2Gemm;
#else
      throw runtime_error("Projected Cholesky requires cuSOLVER 11.4.3 or newer");
#endif
    }
    coulomb::InverseHalf solve(blas.h, q, method, vectors.p, metric_inv.p, limit);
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
    solve.scale(vectors.p, threshold);
    solve.reconstruct(vectors.p, metric_inv.p);
    if (cfg.profile) {
      check(cudaStreamSynchronize(nullptr));
      auto end = Clock::now();
      std::ostringstream msg;
      msg << "  CUDA_METRIC source=" << (raw ? "cpu" : "cuda")
          << " method=" << (method == MetricInverse::FP64 ? "fp64" :
                              method == MetricInverse::Ozaki2 ? "ozaki2" : "ozaki2_gemm")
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
        if (s.l > 2) throw runtime_error("CUDA ERI supports primary s through d; use gpu.integrals=false");
      for (auto& s : aux.shells)
        if (s.l > 4) throw runtime_error("CUDA ERI supports auxiliary s through g");
    }
#ifdef BAGEL_GEMMUL8
    if (cfg.pipeline) {
      wait_for_prefetch();
      pipe.prepare(cfg, ao, aux, device, blas.h, ops, metric_inv, L);
      return;
    }
#endif
    const auto plan = plan_storage(cfg.storage, n, q, budget, cfg.host_budget, raw_cpu != nullptr, cfg.ozaki2);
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
      if (cfg.ozaki2)
        ops.whiten(blas.h, false, q, cols, metric_inv.p, buf.p, white.p);
      else
#endif
        apply_metric(buf.p, white.p, cols);
      if (stream)
        white.download(host.data() + offset * q, cols * q);
      else if (dense) {
#ifdef BAGEL_GEMMUL8
        if (cfg.ozaki2)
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
    if (cfg.ozaki2) {
      oz2::mirror<<<dim3((n + 31) / 32, (n + 31) / 32, q), dim3(32, 8)>>>(L.p, n);
      check(cudaGetLastError());
    }
#endif
    check(cudaDeviceSynchronize());
    if (reference) norms.report("3c");
#ifdef BAGEL_GEMMUL8
    if (cfg.ozaki2) ops.work.clear();
#endif
  }
  void jk(const double* d, const double* c, int k, double scale, double* j, double* x) override {
    if (cfg.pipeline || !j || !x) throw runtime_error("Invalid CUDA J/K output");
    contract(d, c, k, scale, {j, x}, {});
  }
  void fock(const double* d, const double* c, int k, double scale, const double* core, const double* overlap,
            double* f, double* residual, MatrixLocation location) override {
    if (!cfg.pipeline || !core || !f || bool(overlap) != bool(residual))
      throw runtime_error("Invalid CUDA pipeline Fock output");
    contract(d, c, k, scale, {}, {core, overlap, f, residual, location});
  }

 private:
  struct JKMatrices { double *j, *x; };
  struct FockMatrices {
    const double *core, *overlap;
    double *fock, *residual;
    MatrixLocation location;
  };
  void contract(const double* d, const double* c, int k, double scale, JKMatrices jk, FockMatrices f) {
    if (k <= 0 || k > n || !d || !c) throw runtime_error("Invalid CUDA RHF contraction");
    auto t = Clock::now();
    const bool on_device = f.location == MatrixLocation::Device;
    const bool reuse_half = cfg.ozaki2 && scale == 1.;
    if (!on_device) {
      coeff.upload(c, size_t(n) * k);
      if (reuse_half && !cfg.pipeline) density.resize(n2);
      else density.upload(d, n2);
    }
    jmat.resize(n2);
    kmat.resize(n2);
    rho.resize(q);
    check(cudaMemset(jmat.p, 0, n2 * 8));
    check(cudaMemset(kmat.p, 0, n2 * 8));
#ifdef BAGEL_GEMMUL8
    if (cfg.pipeline) {
      if (on_device) {
        panel = pipe.build(blas.h, ops, c, k, scale, d, jmat.p, kmat.p, rho.p,
                           f.core, f.fock, f.overlap, f.residual);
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
      direct(k, scale);
    else {
      const bool dense = cfg.storage == Storage::Dense, stream = !host.empty();
      // The dense path only needs space for the occupied half transform.
      if (dense) panel = std::min<size_t>(q, (budget - L.count - metric_inv.count - 5 * n2) / (size_t(k) * n));
      if (!panel) throw runtime_error("Insufficient CUDA memory for an occupied panel");
      if (!dense) slab.resize(size_t(panel) * n2);
      if (cfg.ozaki2 &&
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
        if (cfg.ozaki2) {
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
        check(cublasDgemv(blas.h, CUBLAS_OP_N, rows, n2, &one, b, ld, density.p, 1, &zero, rho.p, 1));
        check(cublasDgemv(blas.h, CUBLAS_OP_T, rows, n2, &one, b, ld, rho.p, 1, &one, jmat.p, 1));
      }
    }
    if (!cfg.pipeline) {
      jmat.download(jk.j, n2);
      kmat.download(jk.x, n2);
      for (int col = 0; col < n; ++col)
        for (int row = 0; row < col; ++row) jk.x[row + col * n] = jk.x[col + row * n];
    }
    if (cfg.profile) {
      if (on_device) check(cudaStreamSynchronize(nullptr));
      std::ostringstream msg;
      msg << "  CUDA_JK seconds=" << std::chrono::duration<double>(Clock::now() - t).count() << " rank=" << k
          << " aux_tile=" << panel << " peak_df_bytes=" << traffic.peak << " h2d_total=" << traffic.h2d
          << " d2h_total=" << traffic.d2h;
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
