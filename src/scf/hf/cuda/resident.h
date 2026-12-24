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

struct SpinOptions {
  int beta = -1;  // -1 denotes RHF, 0 denotes an empty beta space.
  bool restricted = false;
  int diis_start = 0;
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
  // Final spin diagnostics and natural-orbital densities consume the state
  // after the canonical orbitals have been exported.
  virtual double download_spin(double* beta, double* eigenvalues) = 0;
  virtual void natural_orbitals(double* natural, double* negative_occupations) = 0;
  virtual void download_rdms(int occupied, double* alpha, double* beta) = 0;
  virtual size_t spin_calls() const = 0;
};

bool resident_scf_available();

// Reserve SCF storage before the DF planner allocates resident planes.
std::unique_ptr<ResidentSCF> make_resident_scf(DFBackend&, int nao, int nmo, int nocc, int history,
                                               int setup_moduli, int iteration_moduli, SpinOptions spin = {});

}  // namespace gpu
}  // namespace bagel
