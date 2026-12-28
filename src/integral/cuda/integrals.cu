// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/util/cuda/resources.h>
#include <src/integral/cuda/rys.cuh>
#include <src/integral/cuda/high_rys.cuh>
#include <cstdio>

namespace bagel {
namespace gpu {
namespace {
__global__ void compare_tiles(const double* values, size_t tiles, int width, int* failed) {
  size_t tile = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tile >= tiles) return;
  double x2 = 0., y2 = 0., delta2 = 0.;
  for (int i = 0; i < width; ++i) {
    double x = values[tile * width + i], y = values[(tiles + tile) * width + i];
    x2 += x * x;
    y2 += y * y;
    delta2 += sq(x - y);
  }
  if (!isfinite(x2) || !isfinite(y2) || !(delta2 <= 1.e-24 * max(1., max(x2, y2)))) atomicAdd(failed, 1);
}

struct Event {
  cudaEvent_t event = nullptr;
  ~Event() {
    if (event) cudaEventDestroy(event);
  }
  void record() {
    if (!event) check(cudaEventCreate(&event));
    check(cudaEventRecord(event));
  }
};

struct Planner {
  const DeviceBasis& basis;
  int device, sms, warp, l2;
  Event start, middle, stop;
  Buffer<> scratch;
  Buffer<int> errors;

  explicit Planner(const DeviceBasis& dev) : basis(dev) {
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    check(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, device));
    check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
  }

  struct LaunchShape {
    int threads;
    size_t resident;
  };
  LaunchShape shape_for(const void* kernel, size_t jobs, int rows) const {
    int grid, block;
    check(cudaOccupancyMaxPotentialBlockSize(&grid, &block, kernel));
    // Prefer the smallest blocks that still reach the occupancy target.
    // This reduces tail effects for nonuniform primitive loop lengths.
    const size_t target = size_t(grid) * block;
    int active = 0;
    for (int candidate = warp; candidate <= block; candidate += warp) {
      check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, candidate, 0));
      if (size_t(active) * sms * candidate >= target) {
        block = candidate;
        break;
      }
    }
    size_t lanes = (jobs * rows + sms - 1) / sms;
    return {int(std::min<size_t>(block, ((lanes + warp - 1) / warp) * warp)), target};
  }

  template <class Launch>
  void run(int key, size_t jobs, int columns, int rows, int width, int planes, const void* whole,
           const void* split, Launch launch) {
    const auto full = shape_for(whole, jobs, 1);
    int full_threads = full.threads;
    cudaFuncAttributes attr{};
    check(cudaFuncGetAttributes(&attr, whole));
    // A partial wave would disproportionately favor splitting a saturated
    // batch. Do not extrapolate a latency measurement to that regime.
    if (rows == 1 || !attr.localSizeBytes || jobs >= full.resident) {
      launch(false, full_threads, jobs, nullptr);
      return;
    }
    int part_threads = shape_for(split, jobs, rows).threads;
    size_t waves = (jobs + warp - 1) / warp;
    auto shape = std::make_tuple(device, key, waves, columns);
    auto cached = basis.sliced.find(shape);
    bool slice = false;
    if (cached != basis.sliced.end()) {
      slice = cached->second;
    } else {
      // Time both layouts on the same batch. Include enough jobs for the
      // actual occupancy, or skip tuning when free memory is too small.
      size_t free, capacity;
      check(cudaMemGetInfo(&free, &capacity));
      const size_t bytes = l2 ? MemoryBudget{free, capacity}.available(.5, 2 * size_t(l2)) : 0;
      const size_t n = std::min(jobs, bytes / (2 * planes * width * sizeof(double)));
      if (n && (n == jobs || n >= size_t(sms * full_threads))) {
        size_t tiles = n * planes;
        scratch.resize(2 * tiles * width);
        errors.resize(1);
        check(cudaMemset(errors.p, 0, sizeof(int)));
        start.record();
        launch(false, full_threads, n, scratch.p);
        middle.record();
        launch(true, part_threads, n, scratch.p + tiles * width);
        stop.record();
        compare_tiles<<<(tiles + full_threads - 1) / full_threads, full_threads>>>(scratch.p, tiles, width, errors.p);
        check(cudaGetLastError());
        int bad;
        errors.download(&bad, 1);
        float a, b;
        check(cudaEventElapsedTime(&a, start.event, middle.event));
        check(cudaEventElapsedTime(&b, middle.event, stop.event));
        slice = !bad && b < a;
        basis.sliced.emplace(shape, slice);
        if (basis.profile)
          std::fprintf(stderr, "CUDA_RYS_PLAN key=%d jobs=%zu local=%zu sample=%zu whole_us=%.3f split_us=%.3f "
                       "failed=%d selected=%s\n", key, jobs, attr.localSizeBytes, n, 1.e3 * a, 1.e3 * b, bad,
                       slice ? "split" : "whole");
      }
    }
    launch(slice, slice ? part_threads : full_threads, jobs, nullptr);
  }
};

template <int A, int B>
void core_batch(Planner& plan, const Pair* pairs, int count, const Nucleus* atoms, int natom, int n,
                double* s, double* t, double* v) {
  const auto& dev = plan.basis;
  constexpr int rows = 2 * A + 1;
  plan.run(-1 - (10 * A + B), count, natom, rows, rows * (2 * B + 1), 3,
           (const void*)core_integrals<A, B, false>, (const void*)core_integrals<A, B, (A > 0)>,
           [&](bool slice, int block, size_t jobs, double* sample) {
    dim3 grid((jobs + block - 1) / block, slice ? rows : 1);
    if (slice)
      core_integrals<A, B, (A > 0)><<<grid, block>>>(dev.shells.p, dev.prim.p, pairs, jobs, atoms, natom, n,
                                                     s, t, v, sample, count);
    else
      core_integrals<A, B, false><<<grid, block>>>(dev.shells.p, dev.prim.p, pairs, jobs, atoms, natom, n,
                                                   s, t, v, sample, count);
  });
}

template <int A, int B, int C>
void eri_batch(Planner& plan, const Pair* pairs, const Shell* aux, const Primitive* cp, int nc, size_t total,
               double* dst, size_t base, int ld, int q0, bool metric) {
  const auto& dev = plan.basis;
  constexpr int rows = 2 * A + 1;
  plan.run(100 * A + 10 * B + C, total, nc, rows, rows * (2 * B + 1) * (2 * C + 1), 1,
           (const void*)eri<A, B, C, false>, (const void*)eri<A, B, C, (A > 0)>,
           [&](bool slice, int block, size_t jobs, double* sample) {
    dim3 grid((jobs + block - 1) / block, slice ? rows : 1);
    if (slice)
      eri<A, B, C, (A > 0)><<<grid, block>>>(dev.shells.p, dev.prim.p, pairs, aux, cp, nc, jobs, dst, base,
                                             ld, q0, metric, sample, total);
    else
      eri<A, B, C, false><<<grid, block>>>(dev.shells.p, dev.prim.p, pairs, aux, cp, nc, jobs, dst, base,
                                           ld, q0, metric, sample, total);
  });
}

void upload_pairs(const Basis& ao, std::map<int, vector<Pair>>& groups, Buffer<Pair>& pairs) {
  vector<Pair> all;
  auto cost = [&](Pair p) { return ao.shells[p.a].count * ao.shells[p.b].count; };
  for (auto& g : groups) {
    auto& v = g.second;
    std::stable_sort(v.begin(), v.end(), [&](Pair a, Pair b) { return cost(a) < cost(b); });
    all.insert(all.end(), v.begin(), v.end());
  }
  if (!all.empty()) pairs.upload(all);
}
}  // namespace

void one_electron(int device, const Basis& ao, const vector<Nucleus>& nuclei, double* overlap, double* kinetic,
                  double* potential, bool profile) {
  check(cudaSetDevice(device));
  DeviceBasis dev;
  dev.init(ao, profile);
  Buffer<Nucleus> atoms;
  atoms.upload(nuclei);
  const size_t nn = size_t(ao.n) * ao.n;
  Buffer<> s(nn), t(nn), v(nn);
  std::map<int, vector<Pair>> groups;
  for (int j = 0; j < int(ao.shells.size()); ++j)
    for (int i = 0; i <= j; ++i) {
      int a = ao.shells[i].l, b = ao.shells[j].l;
      if (a > b)
        groups[10 * a + b].push_back({i, j});
      else
        groups[10 * b + a].push_back({j, i});
    }
  Buffer<Pair> pairs;
  upload_pairs(ao, groups, pairs);
  Planner plan(dev);
  const Pair* group = pairs.p;
  for (auto& g : groups) {
    const int count = g.second.size();
    switch (g.first) {
#define LAUNCH(A, B) \
  case 10 * A + B: \
    core_batch<A, B>(plan, group, count, atoms.p, nuclei.size(), ao.n, s.p, t.p, v.p); \
    break;
      DISPATCH_CORE
#undef LAUNCH
      default:
        throw runtime_error("CUDA one-electron integrals support primary s through g; use gpu.integrals=false");
    }
    check(cudaGetLastError());
    group += count;
  }
  s.download(overlap, nn);
  t.download(kinetic, nn);
  v.download(potential, nn);
}

void integrals(const Basis& ao, const Basis& aux, const DeviceBasis& dev, int begin, int end, int q0, int ld,
                      double* dst, bool metric, const int* keep) {
  // Enumerate shell pairs, never the Cartesian product with auxiliary shells.
  std::map<int, vector<Pair>> groups;
  const int last = int(ao.shells.size()) - int(metric);
  for (int j = begin; j < end; ++j) {
    int l = ao.shells[j].l;
    if (metric)
      groups[10 * l].push_back({j, last});
    else
      for (int i = 0; i <= j; ++i) {
        if (keep && !keep[triangle(ao.shells[j].offset) + ao.shells[i].offset]) continue;
        int m = ao.shells[i].l;
        if (m > l)
          groups[10 * m + l].push_back({i, j});
        else
          groups[10 * l + m].push_back({j, i});
      }
  }
  std::map<int, vector<Shell>> columns;
  for (auto& s : aux.shells)
    if (s.offset >= q0 && s.offset < q0 + ld) columns[s.l].push_back(s);
  // Adjacent lanes process auxiliary shells with similar primitive loop lengths.
  for (auto& h : columns)
    std::stable_sort(h.second.begin(), h.second.end(),
                     [](const Shell& a, const Shell& b) { return a.count < b.count; });
  Buffer<Pair> pairs;
  Buffer<Primitive> cp;
  cp.upload(aux.primitives);
  Buffer<Shell> cs;
  const size_t base = metric ? 0 : triangle(ao.shells[begin].offset);
  upload_pairs(ao, groups, pairs);
  vector<Shell> all;
  for (const auto& h : columns) all.insert(all.end(), h.second.begin(), h.second.end());
  if (all.empty()) return;
  cs.upload(all);
  Planner plan(dev);
  const Pair* group = pairs.p;
  for (auto& g : groups) {
    const Shell* col = cs.p;
    for (auto& h : columns) {
      size_t total = g.second.size() * h.second.size();
      int key = g.first * 10 + h.first;
      switch (key) {
#define LAUNCH(A, B, C) \
  case 100 * A + 10 * B + C: \
    eri_batch<A, B, C>(plan, group, col, cp.p, h.second.size(), total, dst, base, ld, q0, metric); \
    break;
        DISPATCH_ERI
#undef LAUNCH
        default:
          high_rys::launch<false>(key, dev.shells.p, dev.prim.p, group, col, cp.p, h.second.size(),
                                  total, dst, base, ld, q0, metric, nullptr, 0, nullptr);
      }
      check(cudaGetLastError());
      col += h.second.size();
    }
    group += g.second.size();
  }
}

}  // namespace gpu
}  // namespace bagel
