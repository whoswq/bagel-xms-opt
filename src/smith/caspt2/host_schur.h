// SPDX-License-Identifier: GPL-3.0-or-later
// Extracted from CASPT2.cc, copyright (C) 2014 Quantum Simulation Technologies, Inc.
#pragma once

// Independent host implementation in the redundant basis. Used by
// CASPT2.cc for the non-A1 solve and its explicit operator checks.
#include <src/smith/tensor.h>
#include <src/util/f77.h>
#include <src/util/parallel/thread_budget.h>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace bagel { namespace SMITH { namespace CASPT2 {
namespace {

struct SchurDenseMat2 {
  std::vector<double> data;
  size_t d0 = 0, d1 = 0;
  size_t off0 = 0, off1 = 0;
  inline double operator()(size_t i0, size_t i1) const { return data[i0 + d0 * i1]; }
  inline double& operator()(size_t i0, size_t i1) { return data[i0 + d0 * i1]; }
};

inline SchurDenseMat2 unpack_schur_mat2(const Tensor_<double>& t,
                                        const IndexRange& r0,
                                        const IndexRange& r1) {
  SchurDenseMat2 m;
  m.d0 = static_cast<size_t>(r0.size());
  m.d1 = static_cast<size_t>(r1.size());
  m.off0 = r0.front().offset();
  m.off1 = r1.front().offset();
  m.data.assign(m.d0 * m.d1, 0.0);
  std::vector<double> buf;
  for (const auto& i1 : r1) {
    const size_t n1 = i1.size();
    const size_t base1 = i1.offset() - m.off1;
    for (const auto& i0 : r0) {
      const size_t n0 = i0.size();
      const size_t base0 = i0.offset() - m.off0;
      if (buf.size() < n0 * n1) buf.resize(n0 * n1);
      t.storage_window().rma_get(buf.data(), generate_hash_key(i0, i1));
      for (size_t j1 = 0; j1 < n1; ++j1)
        std::copy_n(buf.data() + j1 * n0, n0, m.data.data() + base0 + m.d0 * (base1 + j1));
    }
  }
  return m;
}

inline void extract_schur_submat2(const SchurDenseMat2& m,
                                  const Index& i0,
                                  const Index& i1,
                                  double* dst) {
  const size_t n0 = i0.size(), n1 = i1.size();
  const size_t b0 = i0.offset() - m.off0, b1 = i1.offset() - m.off1;
  for (size_t j1 = 0; j1 < n1; ++j1)
    std::copy_n(m.data.data() + b0 + m.d0 * (b1 + j1), n0, dst + j1 * n0);
}

inline size_t locate_block_off4(const Tensor_<double>& t,
                                const Index& i0, const Index& i1,
                                const Index& i2, const Index& i3) {
  size_t rank = 0, off = 0, bsz = 0;
  std::tie(rank, off, bsz) = t.storage_window().locate(generate_hash_key(i0, i1, i2, i3));
  (void)rank;
  (void)bsz;
  return off;
}

// Exact Schur-complement helper for the closed-virt-closed-virt (aibj) sector.
// Because CASPT2_residualq has no aibj->aibj coupling when f1 is canonical in closed/virt,
// A_DD(c3,a4,c1,a2) = D*(D + e0loc) + shift^2 is strictly diagonal, and applying S_D^{-1}
// (2/12, 1/12) to I180 cancels every exchange term analytically, collapsing u_D = S_D^{-1} w_D
// to the exact symmetric sum u_D(p,q) = H(p,q) + H(q,p)^T with zero operand packing.
class AibjSchurContext {
  struct PairCA {
    Index c;
    Index a;
    size_t nc = 0, na = 0, mp = 0;
    size_t bc = 0, ba = 0;
    std::vector<double> delta;    // eig[a] - eig[c], length mp = nc * na
    std::vector<double> neg_q_f;  // -0.25 * f1(c, a), length mp = nc * na
  };

  IndexRange closed_;
  IndexRange active_;
  IndexRange virt_;
  double e0loc_ = 0.0;
  double shift2_ = 0.0;
  SchurDenseMat2 g38_;
  SchurDenseMat2 m181_;  // (nv, nx): -sum_{x0} Gamma16(x0, x1) * f1(x0, a)
  SchurDenseMat2 m199_;  // (nc, nx): -2 * sum_{x0} Gamma38(x1, x0) * f1(c, x0)
  std::vector<PairCA> ca_pairs_;
  std::vector<std::pair<size_t, size_t>> sym_pairs_;  // (p, q) with p <= q

  void build_m187(const Tensor_<double>& t_red, const double* t_base, SchurDenseMat2& m187) const {
    m187.d0 = static_cast<size_t>(virt_.size());
    m187.d1 = static_cast<size_t>(closed_.size());
    m187.off0 = virt_.front().offset();
    m187.off1 = closed_.front().offset();
    m187.data.assign(m187.d0 * m187.d1, 0.0);

    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t nca = ca_pairs_.size();
    ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) proc_bind(close) if(nca >= 2 && nth > 1)
#endif
    {
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < nca; ++idx) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const Index& c1 = ca_pairs_[idx].c;
          const Index& a4 = ca_pairs_[idx].a;
          const size_t nc1 = c1.size(), na4 = a4.size();
          const size_t bc1 = ca_pairs_[idx].bc, ba4 = ca_pairs_[idx].ba;
          for (const auto& x0 : active_) {
            const size_t nx0 = x0.size();
            const size_t bx0 = x0.offset() - g38_.off1;
            for (const auto& x1 : active_) {
              const size_t nx1 = x1.size();
              const size_t bx1 = x1.offset() - g38_.off0;
              const double* p0 = t_base + locate_block_off4(t_red, x1, a4, c1, x0);
              const double* p1 = t_base + locate_block_off4(t_red, c1, a4, x1, x0);
              for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
                for (size_t jc1 = 0; jc1 < nc1; ++jc1) {
                  for (size_t ja4 = 0; ja4 < na4; ++ja4) {
                    double acc = 0.0;
                    const double* p0_line = p0 + nx1 * (ja4 + na4 * (jc1 + nc1 * jx0));
                    const size_t p1_base = jc1 + nc1 * (ja4 + na4 * nx1 * jx0);
                    const size_t p1_step = nc1 * na4;
                    for (size_t jx1 = 0; jx1 < nx1; ++jx1) {
                      const double g = g38_(bx1 + jx1, bx0 + jx0);
                      acc += g * (p0_line[jx1] - 2.0 * p1[p1_base + jx1 * p1_step]);
                    }
                    m187(ba4 + ja4, bc1 + jc1) += acc;
                  }
                }
              }
            }
          }
        });
      }
    }
    exc.rethrow_if_any();
  }

  void compute_H_block(const PairCA& P,
                       const PairCA& Q,
                       const Tensor_<double>& t_red,
                       const double* t_base,
                       const SchurDenseMat2& m187,
                       double* H_out,
                       std::vector<double>& mblk_buf) const {
    const size_t n3 = P.nc, n4 = P.na, n1 = Q.nc, n2 = Q.na;
    const size_t mp = P.mp;
    // Part A: H_A(c3,a4; c1,a2) = (-0.25 * f1(c3,a4)) * m187(a2,c1)
    for (size_t j2 = 0; j2 < n2; ++j2) {
      for (size_t j1 = 0; j1 < n1; ++j1) {
        const double mv = m187(Q.ba + j2, Q.bc + j1);
        double* dst = H_out + mp * (j1 + n1 * j2);
        const double* fp = P.neg_q_f.data();
#ifdef _OPENMP
        #pragma omp simd
#endif
        for (size_t rp = 0; rp < mp; ++rp)
          dst[rp] = fp[rp] * mv;
      }
    }
    // Part B & C: direct zero-pack contractions over active index x1
    const int mdim_b = static_cast<int>(mp * n1);
    const int ndim_c = static_cast<int>(n4 * Q.mp);
    for (const auto& x1 : active_) {
      const size_t nx = x1.size();
      // Part B: -0.25 * sum_{x1} t2(c3,a4,c1,x1) * m181(a2,x1)
      {
        const size_t msz = n2 * nx;
        if (mblk_buf.size() < msz) mblk_buf.resize(msz);
        extract_schur_submat2(m181_, Q.a, x1, mblk_buf.data());
        const double* tp = t_base + locate_block_off4(t_red, P.c, P.a, Q.c, x1);
        dgemm_("N", "T", mdim_b, static_cast<int>(n2), static_cast<int>(nx),
               -0.25, tp, mdim_b, mblk_buf.data(), static_cast<int>(n2),
               1.0, H_out, mdim_b);
      }
      // Part C: +0.125 * sum_{x1} m199(c3,x1) * t2(x1,a4,c1,a2)
      {
        const size_t msz = n3 * nx;
        if (mblk_buf.size() < msz) mblk_buf.resize(msz);
        extract_schur_submat2(m199_, P.c, x1, mblk_buf.data());
        const double* tp = t_base + locate_block_off4(t_red, x1, P.a, Q.c, Q.a);
        dgemm_("N", "N", static_cast<int>(n3), ndim_c, static_cast<int>(nx),
               0.125, mblk_buf.data(), static_cast<int>(n3), tp, static_cast<int>(nx),
               1.0, H_out, static_cast<int>(n3));
      }
    }
  }

 public:
  void init(const Tensor_<double>& f1,
            const Tensor_<double>& g16_ten,
            const Tensor_<double>& g38_ten,
            const IndexRange& closed,
            const IndexRange& active,
            const IndexRange& virt,
            const double* eig,
            const double e0loc,
            const double shift2) {
    closed_ = closed;
    active_ = active;
    virt_ = virt;
    e0loc_ = e0loc;
    shift2_ = shift2;

    const SchurDenseMat2 f_ca = unpack_schur_mat2(f1, closed_, virt_);
    const SchurDenseMat2 f_xa = unpack_schur_mat2(f1, active_, virt_);
    const SchurDenseMat2 f_cx = unpack_schur_mat2(f1, closed_, active_);
    const SchurDenseMat2 g16 = unpack_schur_mat2(g16_ten, active_, active_);
    g38_ = unpack_schur_mat2(g38_ten, active_, active_);

    const size_t nc = static_cast<size_t>(closed_.size());
    const size_t nx = static_cast<size_t>(active_.size());
    const size_t nv = static_cast<size_t>(virt_.size());

    // m181(a, x1) = -sum_{x0} f1(x0, a) * Gamma16(x0, x1)
    m181_.d0 = nv;
    m181_.d1 = nx;
    m181_.off0 = virt_.front().offset();
    m181_.off1 = active_.front().offset();
    m181_.data.assign(nv * nx, 0.0);
    dgemm_("T", "N", static_cast<int>(nv), static_cast<int>(nx), static_cast<int>(nx),
           -1.0, f_xa.data.data(), static_cast<int>(nx), g16.data.data(), static_cast<int>(nx),
           0.0, m181_.data.data(), static_cast<int>(nv));

    // m199(c, x1) = -2 * sum_{x0} f1(c, x0) * Gamma38(x1, x0)
    m199_.d0 = nc;
    m199_.d1 = nx;
    m199_.off0 = closed_.front().offset();
    m199_.off1 = active_.front().offset();
    m199_.data.assign(nc * nx, 0.0);
    dgemm_("N", "T", static_cast<int>(nc), static_cast<int>(nx), static_cast<int>(nx),
           -2.0, f_cx.data.data(), static_cast<int>(nc), g38_.data.data(), static_cast<int>(nx),
           0.0, m199_.data.data(), static_cast<int>(nc));

    ca_pairs_.clear();
    ca_pairs_.reserve(static_cast<size_t>(closed_.nblock()) * static_cast<size_t>(virt_.nblock()));
    for (const auto& a : virt_) {
      for (const auto& c : closed_) {
        PairCA p;
        p.c = c;
        p.a = a;
        p.nc = c.size();
        p.na = a.size();
        p.mp = p.nc * p.na;
        p.bc = c.offset() - f_ca.off0;
        p.ba = a.offset() - f_ca.off1;
        p.delta.resize(p.mp);
        p.neg_q_f.resize(p.mp);
        for (size_t ja = 0; ja < p.na; ++ja) {
          const double ea = eig[a.offset() + ja];
          for (size_t jc = 0; jc < p.nc; ++jc) {
            const size_t rp = jc + p.nc * ja;
            p.delta[rp] = ea - eig[c.offset() + jc];
            p.neg_q_f[rp] = -0.25 * f_ca(p.bc + jc, p.ba + ja);
          }
        }
        ca_pairs_.push_back(std::move(p));
      }
    }

    const size_t np = ca_pairs_.size();
    sym_pairs_.clear();
    sym_pairs_.reserve(np * (np + 1) / 2);
    for (size_t q = 0; q < np; ++q)
      for (size_t p = 0; p <= q; ++p)
        sym_pairs_.emplace_back(p, q);
  }

  // Write t_D = D * (-A_DD^{-1} * b_D) into t_red(aibj) (and x_D = -A_DD^{-1} * b_D into amp_aibj if non-null).
  void write_xd_from_bd(Tensor_<double>& t_red,
                        const Tensor_<double>& b_d,
                        Tensor_<double>* amp_aibj = nullptr) const {
    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t np = ca_pairs_.size();
    const size_t ntot = np * np;
    const double* b_base = b_d.storage_window().local_data();
    auto run_body = [&](double* t_base, double* a_base) {
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(nth) proc_bind(close) if(ntot >= 2 && nth > 1)
#endif
      {
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t idx = 0; idx < ntot; ++idx) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            const size_t p = idx % np;
            const size_t q = idx / np;
            const PairCA& P = ca_pairs_[p];
            const PairCA& Q = ca_pairs_[q];
            const size_t mp = P.mp, mq = Q.mp;
            const double* bp = b_base + locate_block_off4(b_d, P.c, P.a, Q.c, Q.a);
            double* tp = t_base + locate_block_off4(t_red, P.c, P.a, Q.c, Q.a);
            double* ap = a_base ? (a_base + locate_block_off4(*amp_aibj, P.c, P.a, Q.c, Q.a)) : nullptr;
            const double* dp = P.delta.data();
            const double e0l = e0loc_;
            const double s2 = shift2_;
            for (size_t cq = 0; cq < mq; ++cq) {
              const double dq = Q.delta[cq];
              const double* bcol = bp + mp * cq;
              double* tcol = tp + mp * cq;
              if (ap) {
                double* acol = ap + mp * cq;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t rp = 0; rp < mp; ++rp) {
                  const double D = dp[rp] + dq;
                  const double x = -bcol[rp] / (D * (D + e0l) + s2);
                  acol[rp] = x;
                  tcol[rp] = D * x;
                }
              } else {
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t rp = 0; rp < mp; ++rp) {
                  const double D = dp[rp] + dq;
                  tcol[rp] = -(D / (D * (D + e0l) + s2)) * bcol[rp];
                }
              }
            }
          });
        }
      }
      exc.rethrow_if_any();
    };
    auto& twin = t_red.storage_window();
    RMAWindow<double>::visit_local(
        {&twin}, {&twin},
        [&](size_t, const std::vector<const double*>&, const std::vector<double*>& tout) {
          if (amp_aibj) {
            auto& awin = amp_aibj->storage_window();
            RMAWindow<double>::visit_local(
                {&awin}, {&awin},
                [&](size_t, const std::vector<const double*>&, const std::vector<double*>& aout) {
                  run_body(tout[0], aout[0]);
                });
          } else {
            run_body(tout[0], nullptr);
          }
        });
  }

  // Fused exact A_DR evaluation + S_D^{-1} + (-A_DD^{-1}) + D-scaling:
  // - Iteration mode (b_d == nullptr, amp_aibj == nullptr): overwrites t_red(aibj) = -(D / A_DD) * u_D(t_R).
  // - Recovery mode (b_d != nullptr, amp_aibj != nullptr): overwrites amp_aibj = -(b_D + u_D(t_R)) / A_DD
  //   and t_red(aibj) = D * amp_aibj.
  void eval_aibj_adr_fused(Tensor_<double>& t_red,
                           const Tensor_<double>* b_d = nullptr,
                           Tensor_<double>* amp_aibj = nullptr) const {
    const bool recovery = (b_d != nullptr && amp_aibj != nullptr);
    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t npairs = sym_pairs_.size();
    const bool run_omp = (npairs >= 2 && nth > 1);
    const double* b_base = recovery ? b_d->storage_window().local_data() : nullptr;

    auto run_body = [&](double* t_base, double* a_base) {
      SchurDenseMat2 m187;
      build_m187(t_red, t_base, m187);

      ::bagel::thread_budget::ParallelExceptionSlot exc;
      const double e0l = e0loc_;
      const double s2 = shift2_;
      constexpr size_t tile = 32;
#ifdef _OPENMP
      #pragma omp parallel num_threads(nth) proc_bind(close) if(run_omp)
#endif
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_guard(run_omp ? 1 : nth);
        std::vector<double> hpq_buf, hqp_buf, mblk_buf;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t idx = 0; idx < npairs; ++idx) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            const size_t p = sym_pairs_[idx].first;
            const size_t q = sym_pairs_[idx].second;
            const PairCA& P = ca_pairs_[p];
            const PairCA& Q = ca_pairs_[q];
            const size_t mp = P.mp, mq = Q.mp;
            const size_t sz = mp * mq;
            if (hpq_buf.size() < sz) hpq_buf.resize(sz);
            compute_H_block(P, Q, t_red, t_base, m187, hpq_buf.data(), mblk_buf);

            double* t_pq = t_base + locate_block_off4(t_red, P.c, P.a, Q.c, Q.a);
            const double* b_pq = recovery ? (b_base + locate_block_off4(*b_d, P.c, P.a, Q.c, Q.a)) : nullptr;
            double* a_pq = recovery ? (a_base + locate_block_off4(*amp_aibj, P.c, P.a, Q.c, Q.a)) : nullptr;
            const double* dp = P.delta.data();
            const double* dq_arr = Q.delta.data();

            if (p < q) {
              if (hqp_buf.size() < sz) hqp_buf.resize(sz);
              compute_H_block(Q, P, t_red, t_base, m187, hqp_buf.data(), mblk_buf);
              double* t_qp = t_base + locate_block_off4(t_red, Q.c, Q.a, P.c, P.a);
              const double* b_qp = recovery ? (b_base + locate_block_off4(*b_d, Q.c, Q.a, P.c, P.a)) : nullptr;
              double* a_qp = recovery ? (a_base + locate_block_off4(*amp_aibj, Q.c, Q.a, P.c, P.a)) : nullptr;
              const double* hpq = hpq_buf.data();
              const double* hqp = hqp_buf.data();

              for (size_t cq0 = 0; cq0 < mq; cq0 += tile) {
                const size_t cq_end = std::min(mq, cq0 + tile);
                for (size_t rp0 = 0; rp0 < mp; rp0 += tile) {
                  const size_t rp_end = std::min(mp, rp0 + tile);
                  for (size_t cq = cq0; cq < cq_end; ++cq) {
                    const double dq = dq_arr[cq];
                    const double* hpq_col = hpq + mp * cq;
                    double* tpq_col = t_pq + mp * cq;
                    if (!recovery) {
                      for (size_t rp = rp0; rp < rp_end; ++rp) {
                        const double u = hpq_col[rp] + hqp[cq + mq * rp];
                        const double D = dp[rp] + dq;
                        const double tv = -(D / (D * (D + e0l) + s2)) * u;
                        tpq_col[rp] = tv;
                        t_qp[cq + mq * rp] = tv;
                      }
                    } else {
                      const double* bpq_col = b_pq + mp * cq;
                      double* apq_col = a_pq + mp * cq;
                      for (size_t rp = rp0; rp < rp_end; ++rp) {
                        const double u = hpq_col[rp] + hqp[cq + mq * rp];
                        const double D = dp[rp] + dq;
                        const double inv_add = -1.0 / (D * (D + e0l) + s2);
                        const double x_pq = (bpq_col[rp] + u) * inv_add;
                        apq_col[rp] = x_pq;
                        tpq_col[rp] = D * x_pq;
                        const double x_qp = (b_qp[cq + mq * rp] + u) * inv_add;
                        a_qp[cq + mq * rp] = x_qp;
                        t_qp[cq + mq * rp] = D * x_qp;
                      }
                    }
                  }
                }
              }
            } else {
              const double* hpp = hpq_buf.data();
              for (size_t cq0 = 0; cq0 < mp; cq0 += tile) {
                const size_t cq_end = std::min(mp, cq0 + tile);
                for (size_t rp0 = 0; rp0 <= cq0; rp0 += tile) {
                  const size_t rp_end = std::min(mp, rp0 + tile);
                  for (size_t cq = cq0; cq < cq_end; ++cq) {
                    const double dq = dp[cq];
                    const double* h_col = hpp + mp * cq;
                    double* t_col = t_pq + mp * cq;
                    const size_t rp_lim = (rp0 == cq0) ? cq : rp_end;
                    if (!recovery) {
                      for (size_t rp = rp0; rp < rp_lim; ++rp) {
                        const double u = h_col[rp] + hpp[cq + mp * rp];
                        const double D = dp[rp] + dq;
                        const double tv = -(D / (D * (D + e0l) + s2)) * u;
                        t_col[rp] = tv;
                        t_pq[cq + mp * rp] = tv;
                      }
                      if (rp0 == cq0) {
                        const double u = 2.0 * h_col[cq];
                        const double D = dq + dq;
                        t_col[cq] = -(D / (D * (D + e0l) + s2)) * u;
                      }
                    } else {
                      const double* b_col = b_pq + mp * cq;
                      double* a_col = a_pq + mp * cq;
                      for (size_t rp = rp0; rp < rp_lim; ++rp) {
                        const double u = h_col[rp] + hpp[cq + mp * rp];
                        const double D = dp[rp] + dq;
                        const double inv_add = -1.0 / (D * (D + e0l) + s2);
                        const double x_pq = (b_col[rp] + u) * inv_add;
                        a_col[rp] = x_pq;
                        t_col[rp] = D * x_pq;
                        const double x_qp = (b_pq[cq + mp * rp] + u) * inv_add;
                        a_pq[cq + mp * rp] = x_qp;
                        t_pq[cq + mp * rp] = D * x_qp;
                      }
                      if (rp0 == cq0) {
                        const double u = 2.0 * h_col[cq];
                        const double D = dq + dq;
                        const double x_cc = -(b_col[cq] + u) / (D * (D + e0l) + s2);
                        a_col[cq] = x_cc;
                        t_col[cq] = D * x_cc;
                      }
                    }
                  }
                }
              }
            }
          });
        }
      }
      exc.rethrow_if_any();
    };

    auto& twin = t_red.storage_window();
    RMAWindow<double>::visit_local(
        {&twin}, {&twin},
        [&](size_t, const std::vector<const double*>&, const std::vector<double*>& tout) {
          if (recovery) {
            auto& awin = amp_aibj->storage_window();
            RMAWindow<double>::visit_local(
                {&awin}, {&awin},
                [&](size_t, const std::vector<const double*>&, const std::vector<double*>& aout) {
                  run_body(tout[0], aout[0]);
                });
          } else {
            run_body(tout[0], nullptr);
          }
        });
  }

  // Exact operator audit for aibj_schur == "check": compares u_D = H_pq + H_qp^T directly against
  // S_D^{-1} w_ref = (2/12)*w_ref(c3,a4,c1,a2) + (1/12)*w_ref(c3,a2,c1,a4) produced by full make_residualq.
  void check_adr_against_w_ref(const Tensor_<double>& t_red, const Tensor_<double>& w_ref) const {
    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t npairs = sym_pairs_.size();
    const bool run_omp = (npairs >= 2 && nth > 1);
    std::vector<double> max_err_v(npairs, 0.0);
    std::vector<double> max_ref_v(npairs, 0.0);

    const double* t_base = t_red.storage_window().local_data();
    const double* w_base = w_ref.storage_window().local_data();
    SchurDenseMat2 m187;
    build_m187(t_red, t_base, m187);

    ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) proc_bind(close) if(run_omp)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_guard(run_omp ? 1 : nth);
      std::vector<double> hpq_buf, hqp_buf, mblk_buf;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < npairs; ++idx) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t p = sym_pairs_[idx].first;
          const size_t q = sym_pairs_[idx].second;
          const PairCA& P = ca_pairs_[p];
          const PairCA& Q = ca_pairs_[q];
          const size_t mp = P.mp, mq = Q.mp;
          const size_t sz = mp * mq;
          if (hpq_buf.size() < sz) hpq_buf.resize(sz);
          compute_H_block(P, Q, t_red, t_base, m187, hpq_buf.data(), mblk_buf);
          if (p < q) {
            if (hqp_buf.size() < sz) hqp_buf.resize(sz);
            compute_H_block(Q, P, t_red, t_base, m187, hqp_buf.data(), mblk_buf);
          }

          const double* w0 = w_base + locate_block_off4(w_ref, P.c, P.a, Q.c, Q.a);
          const double* w1 = w_base + locate_block_off4(w_ref, P.c, Q.a, Q.c, P.a);
          const double* w0_qp = (p < q) ? (w_base + locate_block_off4(w_ref, Q.c, Q.a, P.c, P.a)) : nullptr;
          const double* w1_qp = (p < q) ? (w_base + locate_block_off4(w_ref, Q.c, P.a, P.c, Q.a)) : nullptr;
          double loc_err = 0.0, loc_ref = 0.0;
          constexpr double c0 = 2.0 / 12.0;
          constexpr double c1 = 1.0 / 12.0;
          for (size_t j2 = 0; j2 < Q.na; ++j2) {
            for (size_t j1 = 0; j1 < Q.nc; ++j1) {
              const size_t cq = j1 + Q.nc * j2;
              for (size_t j4 = 0; j4 < P.na; ++j4) {
                for (size_t j3 = 0; j3 < P.nc; ++j3) {
                  const size_t rp = j3 + P.nc * j4;
                  const double u_got = hpq_buf[rp + mp * cq]
                      + (p < q ? hqp_buf[cq + mq * rp] : hpq_buf[cq + mp * rp]);
                  const size_t o0 = j3 + P.nc * (j4 + P.na * (j1 + Q.nc * j2));
                  const size_t o1 = j3 + P.nc * (j2 + Q.na * (j1 + Q.nc * j4));
                  const double u_ref = c0 * w0[o0] + c1 * w1[o1];
                  loc_ref = std::max(loc_ref, std::abs(u_ref));
                  loc_err = std::max(loc_err, std::abs(u_got - u_ref));
                  if (p < q) {
                    const size_t o0q = j1 + Q.nc * (j2 + Q.na * (j3 + P.nc * j4));
                    const size_t o1q = j1 + Q.nc * (j4 + P.na * (j3 + P.nc * j2));
                    const double u_ref_q = c0 * w0_qp[o0q] + c1 * w1_qp[o1q];
                    loc_ref = std::max(loc_ref, std::abs(u_ref_q));
                    loc_err = std::max(loc_err, std::abs(u_got - u_ref_q));
                  }
                }
              }
            }
          }
          max_err_v[idx] = loc_err;
          max_ref_v[idx] = loc_ref;
        });
      }
    }
    exc.rethrow_if_any();

    double max_err = 0.0, max_ref = 0.0;
    for (size_t idx = 0; idx < npairs; ++idx) {
      max_err = std::max(max_err, max_err_v[idx]);
      max_ref = std::max(max_ref, max_ref_v[idx]);
    }
    const double tol = 1.0e-11 * std::max(1.0, max_ref);
    if (!std::isfinite(max_err) || max_err > tol) {
      std::ostringstream oss;
      oss << "aibj_schur check failed (A_DR operator mismatch): max_err=" << max_err
          << " max_ref=" << max_ref << " tol=" << tol;
      throw std::runtime_error(oss.str());
    }
  }
};

} // namespace
} } } // namespace bagel::SMITH::CASPT2
