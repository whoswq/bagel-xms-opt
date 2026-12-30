// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <memory>
#include <src/df/cuda/storage.h>
#include <src/integral/cuda/basis.h>

namespace bagel {
namespace gpu {
struct CasDFLease;
enum class MatrixLocation { Host, Device };
enum class MetricInverse { CPU, FP64, Spectral = 5, Cholesky };
inline bool left_whitener_only(MetricInverse method) {
  return method == MetricInverse::Spectral || method == MetricInverse::Cholesky;
}
struct Settings {
  int device = 0;
  double fraction = 0.8;
  Storage storage = Storage::Auto;
  size_t host_budget = 0;
  bool profile = false;
  bool pipeline = false;
  bool open_shell = false;
  int setup_moduli = 0, iteration_moduli = 0;
  bool ozaki2() const { return setup_moduli != 0; }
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
  // Produce the whitener on device. Only the pipeline accepts a
  // nonsymmetric left factor. A null raw matrix asks
  // the backend to generate the two-center integrals there as well.
  // In async mode the caller retains raw until wait_for_prefetch() or
  // backend destruction. Join before launching any further CUDA work.
  virtual void inverse_metric(const double* raw, MetricInverse method, double threshold, bool async = false) = 0;
  virtual void wait_for_prefetch() = 0;
  // Pass a null inverse_half to consume the result of inverse_metric().
  virtual void prepare(const double* inverse_half, const double* raw, const double* reference) = 0;
  // D supplies the total Coulomb density. The exchange factor may include
  // fractional occupations during the superposition-of-atomic-densities guess.
  // For the second spin, omit D and J together to compute only K in FP64.
  virtual void jk(const double* d, const double* c, int k, double exchange, double* j, double* x) = 0;
  // The pipeline assembles the Fock matrix on-device. S and the DIIS
  // residual are either both provided or both absent (initial guess).
  // All inputs and outputs belong to the same memory space.
  virtual void fock(const double* d, const double* c, int k, double exchange, const double* core,
                    const double* overlap, double* fock, double* residual,
                    MatrixLocation location = MatrixLocation::Host) = 0;
  // Resident open-shell SCF. D is the total density. All pointers are on
  // device, and the two Fock outputs must be distinct. CB may be null for NB=0.
  virtual void spin_fock(const double* d, const double* ca, int na, const double* cb, int nb,
                         const double* core, double* fa, double* fb) = 0;
  // Before whitening, reuse a complete prefetched triangle for the host
  // CASSCF tensor. Return false without writes for streamed or partial data.
  virtual bool has_raw_triangle() const = 0;
  virtual bool export_raw(double* dst) = 0;
  virtual void download_metric(double* dst) = 0;
  virtual size_t scf_headroom() const = 0;
  virtual size_t scf_host_budget() const = 0;
  virtual void reserve_scf_host(size_t bytes) = 0;
  // Retain only the raw AO triangle and its metric, with headroom for
  // the next method. Ownership is transferred through release_cas().
  virtual bool retain_raw(size_t workspace_bytes) = 0;
  virtual bool retain_for_cas(int closed, int active) = 0;
  virtual CasDFLease release_cas() = 0;
  // Invalidate the exchange encoding without recomputing the whitener.
  virtual void exchange_precision(int moduli) = 0;
};
std::unique_ptr<DFBackend> make_df_backend(const Settings&, const Basis&, const Basis&);
}  // namespace gpu
}  // namespace bagel
