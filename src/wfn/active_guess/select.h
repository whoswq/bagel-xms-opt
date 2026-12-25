// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <src/wfn/active_guess/targets.h>

namespace bagel {
namespace active_guess {

struct Selection {
  Matrix rotation;
  std::vector<std::string> sources;
  int occupied_candidates, virtual_candidates;
};

Selection select(const Projections&, const Matrix& mo_fock, int occupied, int active_occupied,
                 int active_virtual, double threshold, int open = 0);

} // namespace active_guess
} // namespace bagel
