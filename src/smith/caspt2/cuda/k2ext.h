// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <vector>

namespace bagel { namespace gpu {

// A block in the lower triangle of B^T B and both SMITH storage locations.
struct K2Tile {
  int row, col, m, n;
  std::size_t direct, reverse;
};

void k2ext_gram(int q, int p, const double* factors, const std::vector<K2Tile>& tiles,
                double* output, std::size_t limit, std::size_t& bytes);

// Borrow a ready, column-major B(q,p) on the selected device. The output
// remains in host SMITH storage order. Both limit and bytes exclude B.
void k2ext_gram_device(int q, int p, const double* device_factors, const std::vector<K2Tile>& tiles,
                       double* host_output, std::size_t limit, std::size_t& bytes);
void k2ext_gram_device(int q, int p, const double* device_factors, const std::vector<K2Tile>& tiles,
                       double* host_output, std::size_t limit, std::size_t& bytes, bool& used_ozaki);

} }
