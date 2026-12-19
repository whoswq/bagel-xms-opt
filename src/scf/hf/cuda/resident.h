// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <memory>

namespace bagel {
namespace gpu {
class DFBackend;

// The host controls iteration and reporting. Only these scalars and solver
// status codes return to the host between initialization and convergence.
struct SCFStep {
  double energy, residual;
  int converged;
};

class ResidentSCF {
 public:
  virtual ~ResidentSCF() = default;
  virtual void initialize(const double* atomic_density, const double* orthogonalizer,
                          const double* core, const double* overlap) = 0;
  virtual SCFStep evaluate(double nuclear, double threshold) = 0;
  virtual void advance(double level_shift) = 0;
  virtual void download(double* coefficients, double* eigenvalues, double* density) = 0;
};

// Reserve SCF storage before the DF planner allocates resident planes.
std::unique_ptr<ResidentSCF> make_resident_scf(DFBackend&, int nao, int nmo, int nocc, int history);

}  // namespace gpu
}  // namespace bagel
