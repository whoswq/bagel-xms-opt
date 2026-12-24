// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#ifdef BAGEL_CUDA
#include <functional>
#endif
#ifndef __CUDACC__
#include <src/util/f77.h>
#endif

namespace bagel { namespace cas_response {

// One analytic Force call owns the selected device. Other threads, including
// concurrently executing small SMITH tiles, keep the original host BLAS.
struct Options {
  int device = 0;
  double fraction = 0.25;
  double min_flops = 2.e7;
  bool verify = false;
  bool ozaki2 = false;
  int moduli = 18;
  bool automatic_z = false;
  bool automatic_streamed_ci = false;
};

// Scoped to the orbital registrations. Release these before returning the
// temporary Z budget to the rest of the response session.
class ZWorkspace {
  std::size_t saved_ = 0;
#ifdef BAGEL_CUDA
  void borrow(std::size_t need);
#endif
 public:
  ZWorkspace() = default;
#ifdef BAGEL_CUDA
  void prepare(std::size_t aux, std::size_t basis, std::size_t occ);
  void prepare_streamed(std::size_t resident, std::size_t scratch);
  ~ZWorkspace();
#else
  void prepare(std::size_t, std::size_t, std::size_t) {}
#endif
  ZWorkspace(const ZWorkspace&) = delete;
  ZWorkspace& operator=(const ZWorkspace&) = delete;
};

// Separate the adjoint and energy uses of the shared residual operator.
class Adjoint {
  static int& depth() { static thread_local int value = 0; return value; }
 public:
  Adjoint() { ++depth(); }
  ~Adjoint() { --depth(); }
  static const char* phase() { return depth() ? "lambda" : "amplitude"; }
  Adjoint(const Adjoint&) = delete;
  Adjoint& operator=(const Adjoint&) = delete;
};

#ifdef BAGEL_CUDA
class Session {
 public:
  explicit Session(const Options&);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
};
bool enabled() noexcept;
bool fits(std::size_t words) noexcept;
bool in_session() noexcept;
bool verify_enabled() noexcept;
// Called by the session owner, between synchronous solves. Return bytes
// available to the next stage, excluding still-registered operands.
enum class Phase { T, Lambda, LambdaBatch, Z };
struct PhaseBudget {
  std::size_t available;  // parallel pool, or Z allowance
  std::size_t single;     // combined limit for sequential basis + residual
};
PhaseBudget phase_budget(Phase phase, std::size_t limit=0) noexcept;
// Evaluate the unpreconditioned Z residual independently, even after a
// failed CUDA operation has switched the rest of the session to the CPU.
class HostCheck {
  bool active_;
 public:
  explicit HostCheck(bool active=true) noexcept;
  ~HostCheck();
  HostCheck(const HostCheck&) = delete;
  HostCheck& operator=(const HostCheck&) = delete;
};
bool eligible(int m, int n, int k) noexcept;
bool try_gemm(char, char, int, int, int, double, const double*, int,
              const double*, int, double, double*, int, const char*);
bool orbital_df(int naux, int nbas, int nocc, int batch, const double* fdj,
                const double* df, const double* ocz, double* buf);
// The caller owns disposable output buffers. The reference is only evaluated
// when operator verification is requested. Null aa means no induced CI operator.
using FullZCheck = std::function<void(double*, double*, double*, double*)>;
bool orbital_fullz(int naux, int nbas, int nclosed, int nact, bool natural,
                   const double* halfj, const double* ocz, const double* rdm1, const double* rdm2,
                   double* image, double* aa, double* tr, double* ca, const FullZCheck& reference);
#else
inline bool enabled() noexcept { return false; }
inline bool fits(std::size_t) noexcept { return false; }
inline bool in_session() noexcept { return false; }
inline bool verify_enabled() noexcept { return false; }
struct HostCheck { explicit HostCheck(bool = true) noexcept {} };
inline bool eligible(int, int, int) noexcept { return false; }
inline bool try_gemm(char, char, int, int, int, double, const double*, int,
                     const double*, int, double, double*, int, const char*) {
  return false;
}
inline bool orbital_df(int, int, int, int, const double*, const double*, const double*, double*) {
  return false;
}
#endif

// Only callers that own a read-only input throughout its lifetime may
// register it. Immutable objects must die before their Session.
struct Immutable {
#ifdef BAGEL_CUDA
  Immutable(const double*, std::size_t);
  ~Immutable();
#else
  Immutable(const double*, std::size_t) {}
#endif
  Immutable(const Immutable&) = delete;
  Immutable& operator=(const Immutable&) = delete;
};

#ifndef __CUDACC__
inline void gemm(char ta, char tb, int m, int n, int k, double alpha, const double* a,
                 int lda, const double* b, int ldb, double beta, double* c, int ldc,
                 const char* stage = "z") {
#ifdef BAGEL_CUDA
  if (eligible(m, n, k) &&
      try_gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, stage))
    return;
#else
  (void)stage;
#endif
  ::dgemm_(&ta, &tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

inline void gemm(const char* ta, const char* tb, int m, int n, int k, double alpha,
                 const double* a, int lda, const double* b, int ldb, double beta,
                 double* c, int ldc, const char* stage = "z") {
  gemm(*ta, *tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, stage);
}
#endif

} }  // namespace bagel::cas_response
