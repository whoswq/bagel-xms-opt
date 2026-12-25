// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace bagel { namespace gpu {
namespace plan { struct CiPlan; }
class CasCISchur;
class CasCIDenom;
struct CiCsr {
  const uint64_t* offsets;
  const uint32_t* columns;
  const double* values;
  size_t nnz;
};
struct CiPair {
  int i,j,sign;
};
// A complete spin sector has the same pair count for every Givens step.
struct CiStrings {
  int length, count;
  const uint32_t* bits;
  const CiPair* pairs;
};

// A verified single-root generator graph without the reference solver's
// Davidson basis, determinant maps or integration workspace. Device pointers
// are owned by the caller and used on the per-thread default stream.
struct CasGenerators {
  virtual ~CasGenerators() = default;
  virtual size_t bytes() const = 0;
  virtual void ordered(const double* c,double* out) const = 0;
  virtual void project(const double* c,double* out) const = 0;
  // w has q packed columns followed by the one-body action.
  virtual void reduce(const double* w,double* scratch,double* out) const = 0;
};
std::unique_ptr<CasGenerators> make_cas_generators(int n,int rows,int roots,CiCsr ex);

// Scoped to a single real CASSCF solve. Host matrices at the
// interface have the same column order as Table, Dvec and MOFile.
struct CasCI {
  virtual ~CasCI() = default;
  virtual void integrals(const double* h,const double* v) = 0;
  // Refresh the resident diagonal. A null destination skips its host copy.
  virtual void diagonal(double* dst) = 0;
  // Only the selected principal submatrix is copied to the CPU.
  virtual void model(int count,const size_t* indices,double* out) = 0;
  virtual bool davidson(int states,int maxiter,int subspace,size_t ndet,double tolerance,
                        const double* guess,double* roots,double* energies,
                        double& rms,double& audit_sec,int& iterations,size_t& calls) = 0;
  virtual CasCISchur& schur() = 0;
  virtual bool compress(const double* const* input,double* roots,bool normalized) = 0;
  virtual void expand(const double* roots,double* const* output) = 0;
  virtual bool transport_ready() const = 0;
  virtual void prepare_transport(CiStrings alpha,CiStrings beta) = 0;
  virtual bool transport(double* const* vectors,int nstates,int len,const double* rotation) = 0;
  virtual void step_stats(int length,const double* step,double& norm,double& largest) = 0;
  virtual void audit(const double* roots,double* overlap,double* energies,double* rms) = 0;
  virtual void rdm(const double* roots,const double* weights,double* const* one,double* const* two,
                   double* avg1,double* avg2) = 0;
  virtual void rotate(int count,const double* u,double* const* one,double* const* two) = 0;
  virtual CasCIDenom& denom() = 0;
  virtual int active_size() const = 0;
  virtual void core_mo(int nao,const double* active,const double* core,double* h) = 0;
  virtual void pack_mo(const double* h,const double* eri,double* one,double* two) = 0;
  virtual void semicanonical(int nao,int closed,int virt,const double* coeff,const double* fc,
                             const double* fa,const double* rdm,double* rotated,double* eig,
                             double* occup,double* active_trans) = 0;
  virtual void natural(const double* rdm,double* trans,double* occ,int nao,const double* old_active,double* active) = 0;
  // Try a full spin-adapted eigensolve before constructing the Davidson
  // guess. A successful solve also supplies the spectrum for the response.
  virtual bool direct_roots(size_t rows,size_t ndet,int states,int subspace,double tol,
                            double* roots,double* energies,double& rms,double& audit_sec) = 0;
};
std::unique_ptr<CasCI> make_cas_ci(int n,int rows,int ndet,int states,double fraction,
                                  const uint32_t* offsets,const uint32_t* columns,const double* values,
                                  CiCsr ex,CiCsr compress,CiCsr expand,const plan::CiPlan& config);
inline CasCI*& active_ci() {
  static thread_local CasCI* ptr=nullptr;
  return ptr;
}
class CasCIScope {
  CasCI* const previous;
  std::unique_ptr<CasCI> backend;
public:
  explicit CasCIScope(std::unique_ptr<CasCI> ci) : previous(active_ci()), backend(std::move(ci)) {
    active_ci()=backend.get();
  }
  ~CasCIScope() { active_ci()=previous; }
  CasCIScope(const CasCIScope&)=delete;
  CasCIScope& operator=(const CasCIScope&)=delete;
};
} }
