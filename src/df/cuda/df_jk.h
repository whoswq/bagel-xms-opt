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
enum class MetricInverse { CPU, FP64, Ozaki2, Ozaki2Gemm, ProjectedCholesky, Spectral };
inline bool left_whitener_only(MetricInverse method) {
  return method == MetricInverse::ProjectedCholesky || method == MetricInverse::Spectral;
}
struct Settings {
  int device = 0;
  double fraction = 0.8;
  Storage storage = Storage::Auto;
  size_t host_budget = 0;
  bool profile = false;
  bool ozaki2 = false, pipeline = false;
  bool adaptive_reference = false;
  int exchange_moduli = 14, metric_moduli = 18;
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
  virtual void jk(const double* d, const double* c, int k, double exchange, double* j, double* x) = 0;
  // The pipeline assembles the Fock matrix on-device. S and the DIIS
  // residual are either both provided or both absent (initial guess).
  // All inputs and outputs belong to the same memory space.
  virtual void fock(const double* d, const double* c, int k, double exchange, const double* core,
                    const double* overlap, double* fock, double* residual,
                    MatrixLocation location = MatrixLocation::Host) = 0;
  // Before whitening, reuse a complete prefetched triangle for the host
  // CASSCF tensor. Return false without writes for streamed or partial data.
  virtual bool has_raw_triangle() const = 0;
  virtual bool export_raw(double* dst) = 0;
  virtual void download_metric(double* dst) = 0;
  virtual size_t scf_headroom() const = 0;
  virtual size_t scf_host_budget() const = 0;
  virtual void reserve_scf_host(size_t bytes) = 0;
  virtual bool retain_for_cas(int closed, int active) = 0;
  virtual CasDFLease release_cas() = 0;
  // A true result invalidates the last Fock and requests one verification
  // with the more accurate exchange settings. Never decrease precision.
  virtual bool refine_exchange() { return false; }
};
std::unique_ptr<DFBackend> make_df_backend(const Settings&, const Basis&, const Basis&);
}  // namespace gpu
}  // namespace bagel
