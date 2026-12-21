// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <functional>
#include <src/multi/casscf/cuda/ci/ci.h>
#include <src/pt2/nevpt2/cuda/external.h>

namespace bagel { namespace gpu {

// The returned k-by-h block stays valid until the next producer call.
// Only commit the two accumulated Grams after all slabs have completed.
using DoubleSlab = std::function<const double*(std::size_t offset, int k)>;
// Host-side views from a validated singlet CSF table. The single-excitation
// vectors are transposed once so adjacent warp lanes can read adjacent ij.
struct GramCsf {
  CiCsr excitation;
  const double* transposed;
};
struct GramStats {
  bool device_csf;
  std::size_t tile, h2d, d2h;
  Nevpt2GemmStats gemm; // B^T[Z,Zt,D] products only
};
std::size_t nevpt2_gram(int n, std::size_t rows, int tile, const double* singles,
                       const double* v, const double* vt, const DoubleSlab& produce,
                       std::size_t limit, double* gram3, double* projected,
                       const GramCsf* csf=nullptr, GramStats* stats=nullptr, int ozaki=0);

} }
