// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/math/matrix.h>

namespace bagel {

// A solver borrows this provider for one open-shell single point. Both
// spin channels see the same Coulomb density and distinct occupied columns.
class OpenHFBackend {
 public:
  using Focks = std::pair<std::shared_ptr<const Matrix>, std::shared_ptr<const Matrix>>;
  virtual ~OpenHFBackend() = default;
  virtual std::shared_ptr<const Matrix> atomic_fock(const Matrix& core, const Matrix& density) = 0;
  virtual Focks spin_fock(const Matrix& core, const Matrix& density,
                          const MatView& alpha, const MatView& beta) = 0;
  virtual size_t jk_calls() const = 0;
};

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
