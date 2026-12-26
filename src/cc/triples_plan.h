// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <src/cc/triples_spin.h>

namespace bagel { namespace cc { namespace triples_detail {

struct Arrays {
  int o, v;
  const double *eps, *t1, *t2, *ovov, *ovoo, *ovvv, *fov;
};

// The all-equal spatial triple vanishes for spin 1/2. Counts and
// intermediate products fit in signed 32 bits after the BLAS stride check.
inline int count(int n) { return n * (n - 1) * (n + 4) / 6; }

struct Job {
  int i, j, k;
  int slot[6];
};

// Enumerate i >= j >= k without materialising an O(o^3) task list.
// For repeated labels the same raw cube is read in two orientations.
template<class Prepare>
inline Job prepare(int n, int index, Prepare fill) {
  int i = 1, end = n;
  while (end - i > 1) {
    int m = (i + end) / 2;
    if (count(m) <= index) i = m;
    else end = m;
  }
  index -= count(i);
  int j = 0;
  end = i + 1;
  while (end - j > 1) {
    int m = (j + end) / 2;
    if (m * (m + 1) / 2 <= index) j = m;
    else end = m;
  }
  int k = index - j * (j + 1) / 2;
  const int labels[] = {i, j, k};
  Job job{i, j, k, {}};
  for (int p = 0; p < 6; ++p) {
    const int x = labels[permutations[p][0]];
    const int y = labels[permutations[p][1]];
    const int z = labels[permutations[p][2]];
    int q = 0;
    while (q < p && (x != labels[permutations[q][0]] || y != labels[permutations[q][1]]))
      ++q;
    job.slot[p] = q == p ? fill(x, y, z) : job.slot[q];
  }
  return job;
}

bool cuda_energy(const Arrays& input, std::size_t limit_bytes, double fraction, int device, double& energy,
                 std::size_t borrowed_device_bytes=0, bool try_mixed=false);

} } }
