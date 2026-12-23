// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/integral/cuda/basis.h>

namespace bagel { namespace gpu {

// Atom indices refer to the original geometry, one per contracted shell.
struct GradientBasis : Basis {
  std::vector<int> atom;
};
struct GradientStats {
  size_t panels = 0, peak = 0, pinned = 0, h2d = 0, d2h = 0;
};

// Q[P + naux*(i + nao*j)] need not be symmetric. Output is only
// committed after every panel has succeeded.
bool df_gradient(const GradientBasis& ao, const GradientBasis& aux, int natom,
                 const std::vector<const double*>& density, size_t budget,
                 int threads, std::vector<double>& out, GradientStats& stats);

} } // bagel::gpu
