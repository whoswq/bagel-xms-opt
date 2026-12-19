// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/integral/cuda/rys.cuh>
#include <map>

namespace bagel {
namespace gpu {
void one_electron(int device, const Basis& ao, const vector<Nucleus>& nuclei, double* overlap, double* kinetic,
                  double* potential) {
  check(cudaSetDevice(device));
  DeviceBasis dev;
  dev.init(ao);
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
  for (auto& g : groups) {
    pairs.upload(g.second);
    const int count = g.second.size();
    switch (g.first) {
#define LAUNCH(A, B)                                                                                      \
  case 10 * A + B:                                                                                        \
    core_integrals<A, B><<<(count + 127) / 128, 128>>>(dev.shells.p, dev.prim.p, pairs.p, count, atoms.p, \
                                                       nuclei.size(), ao.n, s.p, t.p, v.p);               \
    break;
      DISPATCH_CORE
#undef LAUNCH
      default:
        throw runtime_error("CUDA one-electron integrals support primary s through d");
    }
    check(cudaGetLastError());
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
  for (auto& g : groups) {
    pairs.upload(g.second);
    for (auto& h : columns) {
      cs.upload(h.second);
      size_t total = g.second.size() * h.second.size();
      int key = g.first * 10 + h.first;
      switch (key) {
#define LAUNCH(A, B, C)                                                                                        \
  case 100 * A + 10 * B + C:                                                                                   \
    eri<A, B, C><<<(total + 127) / 128, 128>>>(dev.shells.p, dev.prim.p, pairs.p, cs.p, cp.p, h.second.size(), \
                                               total, dst, base, ld, q0, metric);                              \
    break;
        DISPATCH_ERI
#undef LAUNCH
        default:
          throw runtime_error("Unsupported CUDA shell triple");
      }
      check(cudaGetLastError());
    }
  }
}

}  // namespace gpu
}  // namespace bagel
