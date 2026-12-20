// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

namespace bagel { namespace gpu {

// Policy for CI kernel comparisons. In production all adaptive choices
// stay automatic. Only the historical comparison driver can force a path.
struct CiTuning {
  enum class Matrix { automatic, implicit, csr };
  Matrix matrix = Matrix::automatic;
  bool tiled_gemm = false, legacy_csr = false;
  int gram = -1, davidson = -1, schur_rhs = -1;  // auto
  int schur_fast = 3;  // consider both panels and projection tiles
  int spmm = 4;        // group width for a full eight-state panel
};

#ifndef BAGEL_CI_DIAGNOSTICS
constexpr CiTuning ci_tuning() { return {}; }
#endif

} }  // namespace bagel::gpu
