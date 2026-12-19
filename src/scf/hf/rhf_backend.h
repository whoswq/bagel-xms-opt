// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/math/matrix.h>

namespace bagel {

// Optional single-point DF provider, borrowed for one RHF solve. The solver
// owns the SCF state, density, energy, DIIS history and convergence test.
class RHFBackend {
 public:
  virtual ~RHFBackend() = default;
  virtual void diagonalize(DistMatrix&, VectorB&) = 0;
  // Occupied columns are contiguous (nbasis x nocc). A null pointer denotes
  // the fractional atomic guess. With S supplied, the provider may also
  // return FDS - SDF. Otherwise the solver forms it from the returned F.
  virtual std::shared_ptr<const Matrix> fock(const Matrix& core, const Matrix& density,
      const MatView* occupied, const Matrix* overlap, std::shared_ptr<const Matrix>& residual) = 0;
};

}
