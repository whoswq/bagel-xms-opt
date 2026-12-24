// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/cuda/resources.h>
#include <cstddef>
#include <memory>
#include <vector>

namespace bagel { namespace gpu {

// One instance per state solve. The host owns the small dense solve. Device slots follow LinearRM's drop-second policy.
class Caspt2Space {
  struct Storage;
  std::unique_ptr<Storage> data_;
public:
  // Pure energy has no gradient session to own a phase budget.
  static MemoryBudget memory() noexcept;
  Caspt2Space(std::size_t rows, int capacity, std::size_t budget);
  ~Caspt2Space();
  std::size_t bytes() const;
  // Borrow the unused tail of a fresh basis. The caller must stop using
  // it before the first action and may reuse it only after convergence.
  double* boundary_workspace(std::size_t elements);
  // Device addresses valid until the next project(). In resident mode
  // the A1 operator writes directly into the incoming Krylov slot.
  struct Slot {
    double *grad, *denom, *next, *c, *sigma;
  };
  Slot incoming();
  void init(std::size_t offset, std::size_t count, const double* grad, const double* denom);
  void append(std::size_t offset, std::size_t count, const double* x, const double* sigma);
  // Interleaved C^T c_last, S^T s_last, followed by s_last^T grad.
  std::vector<double> project(int size);
  // Combine first pair, precondition the new residual, return both norms.
  std::vector<double> combine(const double* weights, double shift2);
  std::vector<double> combine(const double* weights, double shift2, bool fast);
  // Keep the current solution as the first input and discard old actions.
  void restart_solution();
  void read(std::size_t offset, std::size_t count, double* c, double* s, double* next);
};

} }
