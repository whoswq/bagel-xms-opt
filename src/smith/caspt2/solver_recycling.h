// SPDX-License-Identifier: GPL-3.0-or-later
// Extracted from CASPT2.cc, copyright (C) 2014 Quantum Simulation Technologies, Inc.
#pragma once

// Private to CASPT2.cc. The owner of a converged T solution also owns
// its projected diagonal and any reusable (u, A u) pairs for lambda.
#include <src/smith/caspt2/solver_vectors.h>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

namespace bagel { namespace SMITH { namespace CASPT2 {
namespace {

struct OperatorFingerprint {
  int nstates = 0;
  bool sssr = false;
  bool shift_imag = false;
  double shift = 0.0;
  std::vector<double> e0all;
  OperatorFingerprint() = default;
  OperatorFingerprint(const int ns, const bool sr, const bool si, const double sh, std::vector<double> e0)
      : nstates(ns), sssr(sr), shift_imag(si), shift(sh), e0all(std::move(e0)) {}
  bool matches(const OperatorFingerprint& o) const {
    return nstates == o.nstates && sssr == o.sssr && shift_imag == o.shift_imag &&
           shift == o.shift && e0all == o.e0all;
  }
};

struct RecycledBasisPair {
  std::shared_ptr<MultiTensor_<double>> u;
  std::shared_ptr<MultiTensor_<double>> w;  // w = A_l * u, W^T W = I
};

struct StateKrylovCache {
  bool schur_mode = false;
  double max_cond = 1.0;
  std::vector<RecycledBasisPair> pairs;
};

struct ProjectedDiagEntry {
  std::weak_ptr<Orthogonal_Basis> owner;
  std::vector<std::shared_ptr<MultiTensor_<double>>> diag_projected;
  std::vector<uint8_t> state_conv;
  OperatorFingerprint fp;
  std::vector<StateKrylovCache> krylov_recycle;
};

std::mutex& projected_diag_mutex() {
  static std::mutex m;
  return m;
}

std::map<const Orthogonal_Basis*, ProjectedDiagEntry>& projected_diag_store() {
  static std::map<const Orthogonal_Basis*, ProjectedDiagEntry> store;
  return store;
}

void store_projected_diag(const std::shared_ptr<Orthogonal_Basis>& owner,
                          std::vector<std::shared_ptr<MultiTensor_<double>>> diag,
                          std::vector<uint8_t> state_conv,
                          OperatorFingerprint fp = OperatorFingerprint{},
                          std::vector<StateKrylovCache> krylov_recycle = {}) {
  std::lock_guard<std::mutex> lock(projected_diag_mutex());
  auto& store = projected_diag_store();
  for (auto it = store.begin(); it != store.end(); ) {
    if (it->second.owner.expired()) it = store.erase(it);
    else ++it;
  }
  store[owner.get()] = ProjectedDiagEntry{
      owner, std::move(diag), std::move(state_conv), std::move(fp), std::move(krylov_recycle)};
}

std::vector<std::shared_ptr<MultiTensor_<double>>> lookup_projected_diag(const Orthogonal_Basis* owner) {
  std::lock_guard<std::mutex> lock(projected_diag_mutex());
  auto& store = projected_diag_store();
  auto it = store.find(owner);
  if (it == store.end() || it->second.owner.expired()) return {};
  return it->second.diag_projected;
}

bool is_state_converged(const Orthogonal_Basis* owner, int istate) {
  std::lock_guard<std::mutex> lock(projected_diag_mutex());
  auto& store = projected_diag_store();
  auto it = store.find(owner);
  if (it == store.end() || it->second.owner.expired()) return false;
  return istate >= 0 && static_cast<size_t>(istate) < it->second.state_conv.size()
      && (it->second.state_conv[istate] != 0);
}

void erase_projected_diag(const Orthogonal_Basis* owner) {
  std::lock_guard<std::mutex> lock(projected_diag_mutex());
  auto& store = projected_diag_store();
  for (auto it = store.begin(); it != store.end(); ) {
    if (it->first == owner || it->second.owner.expired()) it = store.erase(it);
    else ++it;
  }
}

bool checkout_krylov_state(const Orthogonal_Basis* owner,
                           const OperatorFingerprint& fp,
                           const int istate,
                           const bool schur_mode,
                           StateKrylovCache& out) {
  std::lock_guard<std::mutex> lock(projected_diag_mutex());
  auto& store = projected_diag_store();
  auto it = store.find(owner);
  if (it == store.end() || it->second.owner.expired()) return false;
  if (!it->second.fp.matches(fp)) return false;
  if (istate < 0 || static_cast<size_t>(istate) >= it->second.krylov_recycle.size()) return false;
  auto& slot = it->second.krylov_recycle[static_cast<size_t>(istate)];
  if (!slot.pairs.empty() && slot.schur_mode != schur_mode) return false;
  out = std::move(slot);
  slot = StateKrylovCache{};
  slot.schur_mode = schur_mode;
  out.schur_mode = schur_mode;
  return true;
}

void restore_krylov_state(const Orthogonal_Basis* owner,
                          const OperatorFingerprint& fp,
                          const int istate,
                          StateKrylovCache&& cache) {
  std::lock_guard<std::mutex> lock(projected_diag_mutex());
  auto& store = projected_diag_store();
  auto it = store.find(owner);
  if (it == store.end() || it->second.owner.expired()) return;
  if (!it->second.fp.matches(fp)) return;
  if (istate < 0 || static_cast<size_t>(istate) >= it->second.krylov_recycle.size()) return;
  it->second.krylov_recycle[static_cast<size_t>(istate)] = std::move(cache);
}

struct ScopedKrylovRestore {
  const Orthogonal_Basis* owner = nullptr;
  const OperatorFingerprint* fp = nullptr;
  int istate = -1;
  bool active = false;
  StateKrylovCache cache;

  bool has_basis() const { return active && !cache.pairs.empty(); }

  void engage(const Orthogonal_Basis* o, const OperatorFingerprint* f, const int st, const bool schur_mode) {
    owner = o;
    fp = f;
    istate = st;
    active = checkout_krylov_state(owner, *fp, istate, schur_mode, cache);
  }
  ~ScopedKrylovRestore() {
    if (active && owner && fp)
      restore_krylov_state(owner, *fp, istate, std::move(cache));
  }
};

class RecyclingCASPT2LinearRM : public bagel::SMITH::CASPT2::CASPT2LinearRM {
 public:
  using bagel::SMITH::CASPT2::CASPT2LinearRM::CASPT2LinearRM;
  const MultiTensor_<double>* front_c_ptr() const {
    return c_.empty() ? nullptr : c_.front().get();
  }
  const MultiTensor_<double>* front_sigma_ptr() const {
    return sigma_.empty() ? nullptr : sigma_.front().get();
  }
  std::shared_ptr<MultiTensor_<double>> take_front_sigma() {
    if (!sigma_.empty() && sigma_.front().use_count() == 1) {
      auto out = std::const_pointer_cast<MultiTensor_<double>>(std::move(sigma_.front()));
      sigma_.pop_front();
      return out;
    }
    return sigma_.empty() ? nullptr : sigma_.front()->copy();
  }
};

void mt_project_rhs(const std::vector<RecycledBasisPair>& pairs,
                    const MultiTensor_<double>& g,
                    std::vector<double>& y_out,
                    double& g_norm2_out) {
  const size_t m = pairs.size();
  y_out.assign(m, 0.0);
  g_norm2_out = 0.0;
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  for (size_t s = 0; s < g.nref(); ++s) {
    const double gf = g.fac(s);
    g_norm2_out += gf * gf;
    for (size_t k = 0; k < m; ++k)
      y_out[k] -= pairs[k].w->fac(s) * gf;
    if (!g.at(s)) continue;
    std::vector<const RMAWindow<double>*> inputs;
    inputs.reserve(m + 1);
    for (size_t k = 0; k < m; ++k)
      inputs.push_back(&pairs[k].w->at(s)->storage_window());
    inputs.push_back(&g.at(s)->storage_window());
    RMAWindow<double>::visit_local(
        inputs, {},
        [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>&) {
          if (!n) return;
          const size_t cols = m + 1;
          const size_t panels = 1 + (n - 1) / panel_rows;
          std::vector<double> partial(panels * cols, 0.0);
          const double* gv = view[m];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
          for (size_t p = 0; p < panels; ++p) {
            const size_t beg = p * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - beg);
            double* outp = partial.data() + p * cols;
            const double* gp = gv + beg;
            double g2 = 0.0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:g2)
#endif
            for (size_t j = 0; j < len; ++j)
              g2 += gp[j] * gp[j];
            outp[m] = g2;
            for (size_t k = 0; k < m; ++k) {
              const double* wp = view[k] + beg;
              double d = 0.0;
#ifdef _OPENMP
              #pragma omp simd reduction(+:d)
#endif
              for (size_t j = 0; j < len; ++j)
                d += wp[j] * gp[j];
              outp[k] = d;
            }
          }
          for (size_t p = 0; p < panels; ++p) {
            const double* outp = partial.data() + p * cols;
            for (size_t k = 0; k < m; ++k)
              y_out[k] -= outp[k];
            g_norm2_out += outp[m];
          }
        });
  }
}

double mt_linear_combine_uw_and_add_rhs(const std::vector<RecycledBasisPair>& pairs,
                                        const std::vector<double>& y,
                                        const MultiTensor_<double>& rhs,
                                        MultiTensor_<double>& x_out,
                                        MultiTensor_<double>& r_out) {
  const size_t m = pairs.size();
  if (m == 0) return mt_norm_parallel(rhs);
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  double r_norm2 = 0.0;
  for (size_t sec = 0; sec < x_out.nref(); ++sec) {
    double fx = 0.0, fs = 0.0;
    for (size_t k = 0; k < m; ++k) {
      fx += y[k] * pairs[k].u->fac(sec);
      fs += y[k] * pairs[k].w->fac(sec);
    }
    x_out.fac(sec) = fx;
    const double fr = rhs.fac(sec) + fs;
    r_out.fac(sec) = fr;
    r_norm2 += fr * fr;
    if (!x_out.at(sec)) continue;
    std::vector<const RMAWindow<double>*> inputs;
    inputs.reserve(2 * m + 1);
    for (size_t k = 0; k < m; ++k) {
      inputs.push_back(&pairs[k].u->at(sec)->storage_window());
      inputs.push_back(&pairs[k].w->at(sec)->storage_window());
    }
    inputs.push_back(&rhs.at(sec)->storage_window());
    std::vector<RMAWindow<double>*> outputs = {
        &x_out.at(sec)->storage_window(),
        &r_out.at(sec)->storage_window()
    };
    RMAWindow<double>::visit_local(
        inputs, outputs,
        [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>& write) {
          if (!n) return;
          const size_t panels = 1 + (n - 1) / panel_rows;
          std::vector<double> partial(panels, 0.0);
          double* xp = write[0];
          double* rp = write[1];
          const double* gv = view[2 * m];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
          for (size_t p = 0; p < panels; ++p) {
            const size_t beg = p * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - beg);
            const double y0 = y[0];
            const double* u0 = view[0] + beg;
            const double* w0 = view[1] + beg;
            const double* gp = gv + beg;
            double* xo = xp + beg;
            double* ro = rp + beg;
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t j = 0; j < len; ++j) {
              xo[j] = y0 * u0[j];
              ro[j] = gp[j] + y0 * w0[j];
            }
            for (size_t k = 1; k < m; ++k) {
              const double yk = y[k];
              const double* uk = view[2 * k] + beg;
              const double* wk = view[2 * k + 1] + beg;
#ifdef _OPENMP
              #pragma omp simd
#endif
              for (size_t j = 0; j < len; ++j) {
                xo[j] += yk * uk[j];
                ro[j] += yk * wk[j];
              }
            }
            double loc = 0.0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:loc)
#endif
            for (size_t j = 0; j < len; ++j)
              loc += ro[j] * ro[j];
            partial[p] = loc;
          }
          for (size_t p = 0; p < panels; ++p)
            r_norm2 += partial[p];
        });
  }
  return std::sqrt(r_norm2);
}

bool append_orthonormal_pair_move_w(StateKrylovCache& cache,
                                    const MultiTensor_<double>& u_src,
                                    std::shared_ptr<MultiTensor_<double>> w_owned,
                                    const int max_vecs) {
  if (max_vecs <= 0 || static_cast<int>(cache.pairs.size()) >= max_vecs || !w_owned) return false;
  if (!mt_same_layout(u_src, *w_owned)) return false;
  if (!cache.pairs.empty() && !mt_same_layout(*cache.pairs[0].u, u_src)) return false;
  const double w_orig_norm = mt_norm_parallel(*w_owned);
  const double u_orig_norm = mt_norm_parallel(u_src);
  if (!std::isfinite(w_orig_norm) || !std::isfinite(u_orig_norm) ||
      w_orig_norm <= 1.0e-14 || u_orig_norm <= 1.0e-14)
    return false;

  auto u = u_src.copy();
  auto w = std::move(w_owned);
  double wn = w_orig_norm;
  if (!cache.pairs.empty()) {
    // Two-pass Modified Gram-Schmidt in W-space preserving w = A * u identically.
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& p : cache.pairs) {
        const double alpha = mt_dot_parallel(*p.w, *w);
        if (alpha != 0.0) {
          mt_axpy_parallel(-alpha, *p.w, *w);
          mt_axpy_parallel(-alpha, *p.u, *u);
        }
      }
    }
    wn = mt_norm_parallel(*w);
    const double un = mt_norm_parallel(*u);
    // Keep condition number bounded <= 1e4 so ||A*x0 - W*y|| <= ~1e-11 * ||g||.
    if (!std::isfinite(wn) || !std::isfinite(un) ||
        wn <= 1.0e-4 * w_orig_norm || wn <= 1.0e-14 || un <= 1.0e-14)
      return false;
    cache.max_cond = std::max(cache.max_cond, w_orig_norm / wn);
  }
  const double inv_wn = 1.0 / wn;
  mt_scale_parallel(inv_wn, *u);
  mt_scale_parallel(inv_wn, *w);
  cache.pairs.push_back(RecycledBasisPair{std::move(u), std::move(w)});
  return true;
}

// x0 = U y and r0 = g + W y, with W = A U and y = -W^T g.
// Sequential LinearRM normalizes the correction RHS. Block lambda keeps
// it unscaled. Both must accept or reject the same projected initial guess.
struct KrylovSeed {
  enum class Kind { unavailable, converged, correction };
  Kind kind = Kind::unavailable;
  std::shared_ptr<MultiTensor> x, residual;
  double norm = 0.0, error = 0.0;
};

KrylovSeed project_krylov_seed(const StateKrylovCache& cache, const MultiTensor& rhs,
                               double full_scale, double conv_thresh, SolverWorkspace* workspace) {
  if (cache.pairs.empty() || !mt_same_layout(*cache.pairs.front().w, rhs)) return {};

  std::vector<double> y;
  double g_norm2 = 0.0;
  mt_project_rhs(cache.pairs, rhs, y, g_norm2);
  double proj_norm2 = 0.0;
  for (double v : y) proj_norm2 += v * v;
  // At least a quarter of the squared norm must lie in the cached space.
  if (!(g_norm2 > 0.0 && proj_norm2 >= 0.25 * g_norm2)) return {};

  auto acquire = [&]() {
    return workspace ? workspace->acquire_matching(rhs, /*zero_it=*/false) : rhs.clone();
  };
  auto x = acquire();
  auto r = acquire();
  const double norm = mt_linear_combine_uw_and_add_rhs(cache.pairs, y, rhs, *x, *r);
  const double error = norm / full_scale;
  const double g_norm = std::sqrt(g_norm2);
  const double safe_tol = 0.05 * conv_thresh * full_scale;
  const bool safe_zero_iter = std::isfinite(norm) && error < 0.25 * conv_thresh &&
      cache.max_cond < 1.0e4 && cache.max_cond * 1.0e-13 * g_norm < safe_tol;
  const bool safe_shift = std::isfinite(norm) && norm > 1.0e-30 &&
      cache.max_cond * 1.0e-14 * g_norm < safe_tol;
  if (safe_zero_iter || safe_shift)
    return {safe_zero_iter ? KrylovSeed::Kind::converged : KrylovSeed::Kind::correction,
            std::move(x), std::move(r), norm, error};

  if (workspace) {
    workspace->release_multitensor(std::move(x));
    workspace->release_multitensor(std::move(r));
  }
  return {};
}

struct PendingLambdaDiag {
  const Orthogonal_Basis* owner = nullptr;
  int nstates = 0;
  std::vector<std::shared_ptr<MultiTensor_<double>>> diag;
  std::vector<double> weights;
  bool active = false;
};

std::mutex& pending_lambda_diag_mutex() {
  static std::mutex m;
  return m;
}

PendingLambdaDiag& pending_lambda_diag() {
  static PendingLambdaDiag p;
  return p;
}

void clear_pending_lambda_diag() {
  std::lock_guard<std::mutex> lock(pending_lambda_diag_mutex());
  pending_lambda_diag() = PendingLambdaDiag{};
}

struct ScopedPendingLambdaDiag {
  ~ScopedPendingLambdaDiag() { clear_pending_lambda_diag(); }
};

} // namespace
} } } // namespace bagel::SMITH::CASPT2
