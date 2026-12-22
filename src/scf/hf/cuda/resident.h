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
  virtual int initialize(const double* atomic_density, double overlap_threshold,
                          const double* core, const double* overlap) = 0;
  virtual SCFStep evaluate(double nuclear, double threshold) = 0;
  virtual void advance(double level_shift) = 0;
  virtual void download_fock(double* fock) = 0;
  virtual void download(double* coefficients, double* eigenvalues, double* density) = 0;
};

bool resident_scf_available();

// Reserve SCF storage before the DF planner allocates resident planes.
std::unique_ptr<ResidentSCF> make_resident_scf(DFBackend&, int nao, int nmo, int nocc, int history,
                                               int setup_moduli, int iteration_moduli);

}  // namespace gpu
}  // namespace bagel
