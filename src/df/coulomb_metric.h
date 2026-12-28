// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>

namespace bagel {
class Matrix;
class PTree;

bool request_chol_svd(const PTree& molecule);

struct CoulombInverse {
  bool full_rank;
  const char* fallback;  // null when the enhanced inverse was accepted
};

// Each caller supplies its own unmodified two-center Coulomb matrix.
// Preserve BAGEL's inverse, rank and projector on every rejected candidate.
CoulombInverse chol_svd_inverse(Matrix& metric, double cutoff, std::size_t workspace_bytes);
bool host_chol_svd(Matrix& metric, double cutoff, const char* source);
}
