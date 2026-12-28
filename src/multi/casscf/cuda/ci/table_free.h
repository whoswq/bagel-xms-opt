// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace bagel { namespace gpu {

std::size_t ci_available_bytes(double fraction);
std::size_t ci_available_bytes(double fraction, int device);

// One column per root, with CSFs in the singlet PathSet order. The caller
// supplies the accepted roots for the next macro step, including retries.
struct TableFreeResult {
  std::vector<double> energies, one, two;
  std::shared_ptr<std::vector<double>> roots;
  double rms = 0., audit_s = 0.;
  int iterations = 0;
  std::size_t rows = 0, actions = 0, audits = 0, restarts = 0;
};

using TableFreeGuess = std::vector<double>(*)(int, int, const double*, const double*, double);
// The new callback receives orbitals, electrons and roots, in that order.
using TableFreeSingletGuess = std::function<std::vector<double>(
    int, int, int, const double*, const double*, double)>;

class TableFreeCI {
 public:
  virtual ~TableFreeCI() = default;
  // One-way switch for the accuracy-correction macroiterations.
  virtual void begin_correction() = 0;
  // MOFile triangular h and pair-by-pair v. The energy includes core.
  // The returned densities are equally weighted, normal ordered RDMs.
  virtual TableFreeResult solve(const double* h, const double* v, double core,
                                int maxiter, double tol, const double* previous) = 0;
};

std::unique_ptr<TableFreeCI> make_table_free_ci(int n, int electrons, int states,
                                                TableFreeSingletGuess guess,
                                                double fraction = 1., std::size_t host_limit = 0);
// Historical half-filled callback for existing research drivers.
std::unique_ptr<TableFreeCI> make_table_free_ci(int n, int states, TableFreeGuess guess,
                                                double fraction = 1., std::size_t host_limit = 0);
} }
