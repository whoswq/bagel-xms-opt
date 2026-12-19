// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <memory>
#include <src/df/cuda/storage.h>
#include <src/integral/cuda/basis.h>

namespace bagel {
namespace gpu {
enum class MatrixLocation { Host, Device };
struct Settings {
  int device = 0;
  double fraction = 0.8;
  Storage storage = Storage::Auto;
  size_t host_budget = 0;
  bool profile = false;
  bool ozaki2 = false, pipeline = false;
  int exchange_moduli = 14;
};
struct Norms {
  double diff = 0, a = 0, b = 0;
  void add(double x, double y, int multiplicity = 1) {
    diff += multiplicity * (x - y) * (x - y);
    a += multiplicity * x * x;
    b += multiplicity * y * y;
  }
  void report(const char* label) const;
};
class DFBackend {
 public:
  virtual ~DFBackend() = default;
  virtual size_t budget_bytes() const = 0;
  virtual void prefetch() = 0;
  virtual void metric(double* v) = 0;
  virtual void prepare(const double* inverse_half, const double* raw, const double* reference) = 0;
  // D supplies the total Coulomb density. The exchange factor may include
  // fractional occupations during the superposition-of-atomic-densities guess.
  virtual void jk(const double* d, const double* c, int k, double exchange, double* j, double* x) = 0;
  // The pipeline assembles the Fock matrix on-device. S and the DIIS
  // residual are either both provided or both absent (initial guess).
  // All inputs and outputs belong to the same memory space.
  virtual void fock(const double* d, const double* c, int k, double exchange, const double* core,
                    const double* overlap, double* fock, double* residual,
                    MatrixLocation location = MatrixLocation::Host) = 0;
};
std::unique_ptr<DFBackend> make_df_backend(const Settings&, const Basis&, const Basis&);
}  // namespace gpu
}  // namespace bagel
