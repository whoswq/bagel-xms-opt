// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/cc/triples.h>
#include <src/cc/triples_plan.h>
#include <src/util/f77.h>
#ifdef HAVE_MKL_H
#include <src/util/parallel/thread_budget.h>
#endif

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <unistd.h>
#endif

namespace bagel { namespace cc { namespace triples_detail {
namespace {

void check_dimensions(int o, int v) {
  // All BLAS strides and cube indices are 32-bit. Products across
  // different cubes use size_t. count also multiplies by n + 4.
  const int n = std::max(o, v);
  if (o < 1 || v < 1 || std::size_t(n) > std::numeric_limits<int>::max() / n / (std::size_t(n) + 4))
    throw std::invalid_argument("CCSD(T) invalid dimensions or cube exceeds LP64 limit");
}

struct Plan {
  bool dual;
  int threads;
  std::size_t per_thread, packed;
};

Plan cpu_plan(int o, int v) {
  int workers = 1;
#ifdef _OPENMP
  workers = omp_get_max_threads();
#endif
  auto cubes = [](int outer, int inner) {
    return (outer == 2 ? 3ul : 6ul) * inner * inner * inner;
  };
  const int nt = std::min(workers, count(o));
  const int ndual = std::min(workers, count(v));
  const std::size_t ov = std::size_t(o) * v;
  const std::size_t packed = ov * (2 + 2 * ov + o * o);
  const std::size_t direct = nt * cubes(o, v);
  const std::size_t dual = packed + ndual * cubes(v, o);
  bool exceeds_cache = false;
#ifdef _SC_LEVEL3_CACHE_SIZE
  const long cache = sysconf(_SC_LEVEL3_CACHE_SIZE);
  exceeds_cache = cache > 0 && direct * sizeof(double) > std::size_t(cache);
#endif
  // Prefer large contiguous GEMMs. For wide virtual spaces, swapping
  // occupied and virtual loops shrinks the per-worker cube from v^3 to o^3.
  // Avoid very narrow GEMMs unless the direct workspace itself is large.
  if ((exceeds_cache && o >= 8 && dual < direct / 2) ||
      (direct * sizeof(double) > (256ul << 20) && dual < direct))
    return {true, ndual, cubes(v, o), packed};
  return {false, nt, cubes(o, v), 0};
}

Arrays dual_view(const Arrays& x, double* storage) {
  const int o = x.o, v = x.v;
  const std::size_t ov = std::size_t(o) * v;
  double *t1 = storage, *fov = t1 + ov, *t2 = fov + ov;
  double *g = t2 + ov * ov, *h = g + ov * ov;
  // Keep the largest integral (ia|bf) in its original layout. The
  // packed Y[baij] = t[ijab] handles both the particle and hole
  // contractions. At fixed c, Y[cfjk] streams through f with stride o^2.
  #pragma omp parallel for schedule(static)
  for (int a = 0; a < v; ++a) {
    for (int i = 0; i < o; ++i) {
      t1[a * o + i] = x.t1[i * v + a];
      if (x.fov) fov[a * o + i] = x.fov[i * v + a];
      std::copy_n(x.ovoo + std::size_t(i * v + a) * o * o, o * o,
                  h + std::size_t(a * o + i) * o * o);
      for (int j = 0; j < o; ++j) {
        for (int b = 0; b < v; ++b) {
          t2[std::size_t(b * v + a) * o * o + i * o + j] =
              x.t2[(std::size_t(i * o + j) * v + a) * v + b];
          g[std::size_t(a * o + i) * ov + b * o + j] =
              x.ovov[std::size_t(i * v + a) * ov + j * v + b];
        }
      }
    }
  }
  return {v, o, x.eps, t1, t2, g, h, x.ovvv, x.fov ? fov : nullptr};
}

template<bool Dual>
void raw_cube(const Arrays& x, int i, int j, int k, double* w) {
  const int o = x.o, v = x.v, vv = v * v;
  // W(ijk;abc) = (ia|bf) t(kj;cf) - (ia|jm) t(mk;bc).
  // Both GEMMs write the same row-major abc cube, without a transpose.
  if (!Dual) {
    const double* left = x.t2 + std::size_t(k * o + j) * vv;
    const double* right = x.t2 + k * vv;
    dgemm_("T", "N", v, vv, v, 1., left, v, x.ovvv + std::size_t(i) * vv * v, v, 0., w, v);
    dgemm_("N", "N", vv, v, o, -1., right, o * vv,
           x.ovoo + std::size_t(i) * v * o * o + j * o, o * o, 1., w, vv);
  } else {
    const double* left = x.t2 + std::size_t(j * o + k) * vv;
    const double* right = x.t2 + std::size_t(k) * o * vv;
    dgemm_("T", "N", v, vv, v, -1., left, v, x.ovoo + std::size_t(i) * vv * v, v, 0., w, v);
    dgemm_("N", "N", vv, v, o, 1., right, vv, x.ovvv + (i * o + j) * o, o * o * o, 1., w, vv);
  }
}

template<bool Dual, bool Fock>
double cpu_energy(const Arrays& x, const Plan& plan, double* storage) {
  const int o = x.o, v = x.v, cube = v * v * v;
  const double *outer = x.eps + (Dual ? v : 0), *inner = x.eps + (Dual ? 0 : o);
  double total = 0.;
  #pragma omp parallel num_threads(plan.threads) reduction(+:total)
  {
#ifdef HAVE_MKL_H
    // Parallelism is over cubes. Nested threaded BLAS can otherwise
    // launch a second team for each independent panel on this worker.
    thread_budget::ScopedMklLocalThreads serial_blas(1);
#endif
    double* base = storage;
#ifdef _OPENMP
    base += omp_get_thread_num() * plan.per_thread;
#endif
    #pragma omp for schedule(dynamic, 1)
    for (int q = 0; q < count(o); ++q) {
      std::size_t used = 0;
      const auto job = prepare(o, q, [&](int i, int j, int k) {
        raw_cube<Dual>(x, i, j, k, base + used * cube);
        return int(used++);
      });
      const double *w[6];
      for (int p = 0; p < 6; ++p) w[p] = base + std::size_t(job.slot[p]) * cube;
      const int i = job.i, j = job.j, k = job.k;
      const double eo = outer[i] + outer[j] + outer[k];
      double sum = 0.;
      for (int a = 0; a < v; ++a) {
        for (int b = 0; b <= a; ++b) {
          const double eab = eo - inner[a] - inner[b];
          // For a == b the all-equal term must not be evaluated.
          const int nc = b + (b != a);
          #pragma omp simd reduction(+:sum)
          for (int c = 0; c < nc; ++c) {
            const double value = spin_sum<Fock, Dual>(o, v, i, j, k, a, b, c, w,
                                                      x.t1, x.t2, x.ovov, x.fov);
            sum += ((a == b || b == c) ? .5 : 1.) * value / (eab - inner[c]);
          }
        }
      }
      total += (Dual ? -1. : 1.) * ((i == j || j == k) ? 1. : 2.) * sum;
    }
  }
  return total;
}
} // namespace
} // namespace triples_detail

std::size_t triples_host_bytes(int o, int v) {
  using namespace triples_detail;
  check_dimensions(o, v);
  if (o == 1 || v == 1) return 0;
  const Plan p = cpu_plan(o, v);
  const auto cpu_bytes = (p.packed + p.threads * p.per_thread) * sizeof(double);
  // GPU pointer batches and block partials are released before a CPU retry.
  return std::max<std::size_t>(cpu_bytes, 1ul << 20);
}

double triples(int o, int v, const double* eps, const double* t1, const double* t2,
               const double* ovov, const double* ovoo, const double* ovvv,
               const double* fov, bool gpu, std::size_t device_bytes, bool& used_gpu,
               double fraction, int device) {
  using namespace triples_detail;
  used_gpu = false;
  check_dimensions(o, v);
  if (o == 1 || v == 1) return 0.;
  if (!eps || !t1 || !t2 || !ovov || !ovoo || !ovvv)
    throw std::invalid_argument("CCSD(T) missing tensor");
  if (!std::all_of(eps, eps + o + v, [](double e) { return std::isfinite(e); }) ||
      !(*std::min_element(eps + o, eps + o + v) - *std::max_element(eps, eps + o) > 1.e-12))
    throw std::runtime_error("CCSD(T) invalid orbital energy or singular gap");
  const Arrays x{o, v, eps, t1, t2, ovov, ovoo, ovvv, fov};
  double energy = 0.;
#ifdef BAGEL_CUDA
  if (gpu && cuda_energy(x, device_bytes, fraction, device, energy)) {
    used_gpu = true;
    return energy;
  }
#else
  (void)device_bytes;
  (void)fraction;
  (void)device;
  if (gpu) std::cout << "CCSD_T_FALLBACK reason=cpu_build\n";
#endif
  const Plan plan = cpu_plan(o, v);
  const auto elements = plan.packed + plan.threads * plan.per_thread;
  std::unique_ptr<double[]> storage(new double[elements]);
  std::cout << "CCSD_T_ROUTE backend=cpu order=" << (plan.dual ? "abcijk" : "ijkabc")
            << " threads=" << plan.threads << " jobs=" << count(plan.dual ? v : o)
            << " workspace_bytes=" << elements * sizeof(double) << '\n';
  if (plan.dual) {
    const Arrays y = dual_view(x, storage.get());
    double* base = storage.get() + plan.packed;
    energy = fov ? cpu_energy<true, true>(y, plan, base) : cpu_energy<true, false>(y, plan, base);
  } else {
    energy = fov ? cpu_energy<false, true>(x, plan, storage.get())
                 : cpu_energy<false, false>(x, plan, storage.get());
  }
  if (!std::isfinite(energy)) throw std::runtime_error("CCSD(T) non-finite triples correction");
  return energy;
}

} }
