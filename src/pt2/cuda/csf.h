// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/multi/casscf/cuda/ci/ci.h>

namespace bagel { namespace gpu {

// Host-side views from a validated singlet CSF table. The single-excitation
// vectors are transposed once so adjacent warp lanes can read adjacent ij.
struct GramCsf {
  CiCsr excitation;
  const double* transposed;
};

} }
