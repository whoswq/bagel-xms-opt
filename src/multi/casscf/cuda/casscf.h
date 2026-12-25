// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/df/cuda/cas_lease.h>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace bagel {
namespace gpu {
namespace plan { struct Hardware; }
// One instance per packed DF store. All host arrays use BAGEL column order.
class CasDF {
 public:
  virtual ~CasDF() = default;
  virtual bool streamed() const { return false; }
  virtual void half(const double* x, int ld, int k, double* out) = 0;
  // Accumulate the Gram matrix of the immediately preceding half transform.
  virtual void gram(int k, double factor, double* fock) = 0;
  // With diagonal_cc, return only q*c elements in cc and retain the
  // full block for the next pairs(...,cc=nullptr,...,reuse_closed=true).
  // Passing ca=nullptr in that mode also stages CA. The following
  // active_grams(...,ac=nullptr,...) then stages AC for the same pairs().
  virtual void diagonal(const double* lc, const double* v, int nv, double* vc,
                        const double* occ = nullptr, double* cc = nullptr, double* ca = nullptr,
                        bool diagonal_cc = false) = 0;
  virtual void sources(const double* w, int count, double* out) = 0;
  // Project c+2a source matrices onto MO diagonals without AO expansion.
  // On insufficient scratch return false, leaving both outputs untouched.
  virtual bool project_sources(const double* w, const double* virt, int nv,
                               const double* closed, double* vd, double* cd) = 0;
  virtual void pairs(const double* lc, const double* la, const double* cc,
                     const double* ca, const double* ac, const double* gamma = nullptr,
                     const double* rdm2 = nullptr, const double* aa_g = nullptr, bool reuse_closed = false) = 0;
  // When the RDMs were supplied, ta is unweighted and ya includes
  // the final gamma product and (Q' + Q'')/4. Otherwise compute J/K only.
  virtual void response(const double* tc, const double* ta, double* yc, double* ya) = 0;
  // keep=true reserves the closed half transform for diagonal(nullptr,...).
  virtual bool build_fock(const double* x, int k, double exchange, double coulomb,
                          double* fock, bool keep) = 0;
  virtual void copy_closed(double* out) = 0;
  // Apply the metric to the already rotated FCI half, leaving LA in lx.
  virtual bool whiten_active(const double* raw, const double* metric, double* la) = 0;
  // Stage LA next to LC, contracting with A before the trial slab is used.
  virtual bool stage_active(const double* raw, const double* metric,
                            const double* active, double* aa) = 0;
  virtual void copy_active(double* out) = 0;
  // Immediately after half(A). Compute -K/2 and the unprojected Q vector.
  // Both active methods return false before writing outputs if scratch is too small.
  // When gamma2 is provided immediately after stage_active, consume L_AA
  // in place and produce the full Fock, Q_MO and the cached L_AA_G.
  virtual bool active_fock(const double* gamma, double* aa_g,double* exchange,double* qao,
                           const double* gamma2=nullptr,const double* coeff=nullptr,int nmo=0) = 0;
  // Project LA on [closed virtual], returning AC and the active Gram matrices
  // in column-major layouts mcaa(c,a*a) and g_av(a*a,nv).
  virtual bool active_grams(const double* la, const double* closed, const double* virt,
                            int nv, double* ac, double* mcaa, double* g_av) = 0;
  // Fixed MO data until the next pairs(). Input and output use contiguous
  // [CA, VA, VC] blocks. False leaves the original host projection available.
  virtual bool hessian(int v,const double* coeff,const double* cfock,const double* afock,
                       const double* qxr,const double* rotation,double* sigma) = 0;
  // Start staging B before the closed Fock. A false return requests
  // the normal host product (also the reference on the first call).
  virtual bool begin_raw(const double* raw,int columns,size_t host_bytes) = 0;
  virtual void finish_raw(const double* active,double* out) = 0;
  // The first completed host second transform supplies a reference. Reuse
  // the device half thereafter only if its entire product matched.
  virtual bool active_eri(const double* raw,const double* x,const double* metric,bool transpose,double* eri,
                          const double* reference_pairs) = 0;
  virtual bool core_energy(int closed,const double* coeff,const double* h,const double* f,double& energy) = 0;
  virtual bool rotate_raw(double* raw,const double* rotation) = 0;
  virtual bool project_focks(int v,const double* coeff,const double* core,const double* active,
                             const double* gamma,const double* qxr,double* fc,double* fa,double* grad,double& rms) = 0;
  // Uncoupled AugHess. The full vectors stay resident until the step
  // is accepted. Other orbital optimizers can still use hessian().
  virtual bool begin_micro(int v,int count,const double* gradient,const double* denominator) = 0;
  virtual void micro_product(int v,const double* coeff,const double* fc,const double* fa,const double* qxr) = 0;
  virtual double micro_residual(double& lambda,double& epsilon,double& stepsize) = 0;
  virtual bool next_micro(double shift,double scale) = 0;
  virtual void end_micro(double* step) = 0;
  virtual bool orbital_update(int v,const double* coeff,const double* step,double norm,double* out) = 0;
  // Non-owning device pointer to L(Q,closed+active,AO) just after pairs().
  virtual const double* resident_pairs() const = 0;
  // A caller owning the Krylov basis may supply device buffers directly.
  // Reserve before generating the first trial so a host fallback remains possible.
  virtual bool reserve_hessian(int v) = 0;
  virtual void device_product(int v,const double* coeff,const double* fc,const double* fa,
                              const double* qxr,const double* trial,double* image) = 0;
  virtual const plan::Hardware& hardware() const = 0;
  // Optional, after begin_raw(). A true return keeps the next active
  // half and its rotations on the device until the next begin_raw().
  // Materialize before CPU reads or exposing the final MOFile to callers.
  virtual bool deferred_raw() = 0;
  virtual void materialize_raw(const double* raw) = 0;
  // Schur coupling needs CA on the host before pairs() consumes the cache.
  virtual void copy_ca(double* out) = 0;
  // Switch only after the initial DF and FCI preparation have finished.
  virtual void begin_iterations() = 0;
  virtual void begin_pt2() = 0;
  virtual bool begin_correction() = 0;
  virtual bool fast_preconditioner() const { return false; }
};
// The host store belongs to PackedWhitenedDF and outlives the device
// object. Only allocate it when a complete device triangle does not fit.
struct CasDFHostStore {
  std::vector<double>* triangle = nullptr;
  size_t bytes = 0;
};
struct CasDFCapacity : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// With a metric, input is raw B(q,n,n). Otherwise it is already whitened
// L(q,n*(n+1)/2). A host copy is optional for validation and replay.
std::unique_ptr<CasDF> make_cas_df(int device, double fraction, int q, int n,
                                   int closed, int active, bool ozaki, const double* input,
                                   const double* metric = nullptr, double* host_copy = nullptr,
                                   CasDFLease lease = {},
                                   CasDFHostStore spill = {}, bool fast = false, size_t ci_reserve = 0);
}
}
