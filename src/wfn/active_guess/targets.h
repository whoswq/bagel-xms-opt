// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <src/wfn/reference.h>

namespace bagel {
namespace active_guess {

enum class Role { Screen, Occupied, Virtual };
struct Target {
  std::string label;
  Role role;
};

struct Projections {
  std::vector<Target> targets;
  std::vector<std::string> valence_labels;
  Matrix valence;    // <RHF MO | normalized MINAO or requested working AO>
  Matrix raw;        // <RHF MO | individual normalized target>
  Matrix all;        // <RHF MO | orthonormal basis of all targets>
  std::shared_ptr<Matrix> screen; // orthonormal basis of AO, shell and pi targets
  bool projection_only = false;
  bool has_working_ao = false;
};

Projections project(const PTree&, const Reference&);

} // namespace active_guess
} // namespace bagel
