// SPDX-License-Identifier: GPL-3.0-or-later
// Restricted singlet Shavitt graphs, with fixed external spatial occupations.
#include <src/multi/casscf/cuda/ci/paths.h>
#include <algorithm>
#include <climits>

namespace {
using Templates = bagel::gpu::guga::PathSet<14>;

// A half-filled graph contains every possible endpoint pattern for this
// many sites. The templates depend on the singly occupied spectators only.
// Drop the half-filled occupation lists after extracting the templates.
Templates templates(int n) {
  Templates t(n, n);
  decltype(t.csf)().swap(t.csf);
  decltype(t.base)().swap(t.base);
  return t;
}

const Templates& paths(int n) {
  if (n <= 12) {
    static const auto t = templates(12);
    return t;
  }
  static const auto t = templates(14);
  return t;
}

struct Block {
  unsigned singles, doubles;
  int address, size;
  int occupancy(int orbital) const {
    return ((singles >> orbital) & 1u) + 2 * ((doubles >> orbital) & 1u);
  }
};

struct Space {
  int a, n, rows = 0;
  std::array<int, 14> power{};
  std::vector<Block> blocks;
  std::vector<int> base;

  Space(int active, int ne, int ntail, const int* tail) : a(active), n(active + ntail) {
    if (a < 1 || a > 12 || ne < 0 || ne > 2*a || ntail < 0 || ntail > 3 || n > 14)
      throw std::invalid_argument("bad CSF space");
    unsigned open = 0, closed = 0;
    for (int i = a; i < n; ++i) {
      if (tail[i-a] == 1) open |= 1u << i;
      else if (tail[i-a] == 2) closed |= 1u << i;
      else if (tail[i-a]) throw std::invalid_argument("bad external occupation");
    }
    const int extra = __builtin_popcount(open);
    if ((ne + extra) % 2) throw std::invalid_argument("no singlet for odd electron count");
    int stride = 1;
    for (int i = 0; i < a; ++i, stride *= 3) power[i] = stride;
    base.assign(stride, -1);
    const unsigned limit = 1u << a;
    std::vector<int> ternary(limit);
    for (unsigned i = 1; i < limit; ++i) ternary[i] = 3 * ternary[i / 2] + (i & 1u);
    // Catalan(k/2) paths per block, ordered by the PathSet local path index.
    constexpr int multiplicity[] = {1, 1, 2, 5, 14, 42, 132, 429};
    for (unsigned s = 0; s < limit; ++s) {
      const int active_open = __builtin_popcount(s);
      if (active_open > ne || (ne - active_open) % 2) continue;
      const int k = active_open + extra;
      for (unsigned d = 0; d < limit; d = (d + s + 1u) & ~s) {
        if (active_open + 2 * __builtin_popcount(d) != ne) continue;
        const int address = ternary[s] + 2 * ternary[d];
        base[address] = rows;
        blocks.push_back({s | open, d | closed, address, multiplicity[k/2]});
        rows += multiplicity[k/2];
      }
    }
  }
};

// E_ij has a single destination occupation per source occupation, but
// multiple connections per spin path. Build each compressed row directly.
template<bool write>
int fill(const Space& dst, const Space& src, int count, const int* pairs,
         int* ptr, int* columns, double* values, int capacity) {
  const auto& t = paths(dst.n);
  const int bits = Templates::bits;
  int pos = 0;
  auto push = [&](unsigned col, double val) {
    if (pos >= capacity) throw std::overflow_error("CSF CSR offset overflow");
    if constexpr (write) {
      columns[pos] = col;
      values[pos] = val;
    }
    ++pos;
  };
  if (!write) *ptr = 0;
  for (int pair = 0; pair < count; ++pair) {
    const int cre = pairs[2*pair], ann = pairs[2*pair+1];
    const int p = std::min(cre, ann), q = std::max(cre, ann), rev = cre > ann;
    if (p < 0 || q >= dst.n) throw std::invalid_argument("bad orbital");
    // The tail is constant over the whole space, so reject a forbidden
    // transition before decoding the active occupation blocks.
    bool valid = true;
    for (int i = dst.a; i < dst.n; ++i)
      valid &= dst.blocks.front().occupancy(i) ==
               src.blocks.front().occupancy(i) + (i == cre) - (i == ann);
    for (const auto& block : dst.blocks) {
      const int a = block.occupancy(p) - 1 + rev, b = block.occupancy(q) + 1 - rev;
      if (!valid || (p != q && (a < 0 || a > 1 || b < 1 || b > 2))) {
        if (!write) std::fill_n(ptr + 1, block.size, pos);
        ptr += block.size;
        continue;
      }
      const int base = src.base.at(block.address - dst.power[cre] + dst.power[ann]);
      if (base == -1) {
        if (!write) std::fill_n(ptr + 1, block.size, pos);
        ptr += block.size;
        continue;
      }
      if (p == q) {
        for (int l = 0; l < block.size; ++l) {
          if (a + 1) push(base + l, a + 1);
          ++ptr;
          if (!write) *ptr = pos;
        }
      } else {
        const unsigned s = block.singles;
        const int before = __builtin_popcount(s & ((1u << p) - 1));
        const int mid = __builtin_popcount(s & ((1u << q) - (2u << p)));
        const int k = __builtin_popcount(s) + (rev ? 0 : 2*(a + 1 - b));
        const int key = ((((k+a)*2+b-1)*15+before)*15+mid)*2+rev;
        const auto first = t.pattern.at(key);
        if (first == UINT32_MAX) throw std::logic_error("missing GUGA pattern");
        for (int l = 0; l < block.size; ++l) {
          const auto row = first + l;
          if constexpr (write) {
            for (auto z = t.off[row]; z < t.off[row+1]; ++z) {
              const unsigned e = t.edge[z];
              push(base + (e & ((1u << bits) - 1)), t.lut[e >> bits]);
            }
          } else {
            const unsigned len = t.off[row+1] - t.off[row];
            if (len > unsigned(capacity - pos)) throw std::overflow_error("CSF CSR offset overflow");
            pos += len;
          }
          ++ptr;
          if (!write) *ptr = pos;
        }
      }
    }
  }
  return pos;
}
} // namespace

extern "C" Space* guga_space(int a, int ne, int ntail, const int* tail, int* rows) try {
  auto* s = new Space(a, ne, ntail, tail);
  *rows = s->rows;
  return s;
} catch (...) { return nullptr; }

extern "C" void guga_free(Space* space) { delete space; }

extern "C" int guga_rows(const Space* dst, const Space* src, int count, const int* pairs,
                         int* ptr, int* columns, double* values, int capacity) try {
  if (!dst || !src || dst->a != src->a || dst->n != src->n || count < 0 ||
      int64_t(count) * dst->rows > INT_MAX) return -1;
  if (!columns) return fill<false>(*dst, *src, count, pairs, ptr, nullptr, nullptr, INT_MAX);
  return fill<true>(*dst, *src, count, pairs, ptr, columns, values, capacity);
} catch (const std::overflow_error&) { return -2; }
  catch (...) { return -1; }
