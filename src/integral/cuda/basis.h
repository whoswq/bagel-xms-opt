// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <vector>

namespace bagel {
namespace gpu {
// Coefficients in this host-side description are already normalized
// by Atom::construct_shells. Keep the parent shell minimum for Rys screening.
struct Shell {
  double xyz[3], minimum;
  int l, offset, first, count;
};
struct Primitive {
  double exponent, weight;
};
struct Basis {
  std::vector<Shell> shells;
  std::vector<Primitive> primitives;
  int n = 0;
};
struct Nucleus {
  double xyz[3], charge;
};
void one_electron(int device, const Basis&, const std::vector<Nucleus>&, double* overlap, double* kinetic,
                  double* potential, bool profile = false);
}  // namespace gpu
}  // namespace bagel
