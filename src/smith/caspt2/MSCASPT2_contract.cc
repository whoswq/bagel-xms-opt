//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: MSCASPT2_contract.cc
// Copyright (C) 2017 Quantum Simulation Technologies, Inc.
//
// Author: Jae Woo Park <jwpk1201@northwestern.edu>
// Maintainer: QSimulate
//
// This file is part of the BAGEL package.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
//

#include <bagel_config.h>
#ifdef COMPILE_SMITH

#include <src/smith/caspt2/MSCASPT2.h>
#include <src/smith/caspt2/ci_projection.h>
#include <src/grad/ci_projection.h>
#include <src/smith/caspt2/fast_density_deci.h>
#include <src/smith/smith_opt_config.h>
#include <src/ci/fci/ci_deriv_pairs.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/native_csf/native_context.h>
#include <src/ci/fci/native_csf/csf_ci_kernel.h>
#include <src/ci/fci/native_csf/csf_ci_rows.h>
#include <src/util/math/cas_response.h>
#include <src/util/parallel/thread_budget.h>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

namespace bagel { namespace SMITH {

struct CIProjectionCache {
#ifdef BAGEL_CUDA
  // The immutable StateRdmCache owns both the CSF table and the D/F
  // source arrays. Drop the device lease before its host owner.
  std::shared_ptr<const csf_rdm4::StateRdmCache> rdm;
  std::shared_ptr<const cas_response::CIProjectionInputs> inputs;
#endif
  // One column per state, independent of the next target's rotation.
  std::weak_ptr<const std::vector<MSCASPT2::detail::FlatDeci3>> d3;
  // A streamed calculation has no resident StateRdmCache. Its V3
  // payload identifies the reference, table, integrals and amplitudes.
  std::weak_ptr<const std::vector<double>> action_v3;
  std::weak_ptr<const Matrix> action_fock;
  std::vector<double> rotation, adjoint;
  using Panels = std::pair<std::shared_ptr<Matrix>, std::shared_ptr<Matrix>>;
  struct Entry {
    Panels panels;
    // Unregister before releasing the host storage, including during unwinding.
    cas_response::Immutable d2, d3f;
    explicit Entry(const Panels& p) : panels(p),
        d2(p.first->data(), p.first->size()), d3f(p.second->data(), p.second->size()) {}
  };
  std::shared_ptr<const Dvec> ci;
  std::shared_ptr<const Matrix> fock;
  bool folded = false;
  std::vector<std::unique_ptr<Entry>> states;
  size_t built = 0, hits = 0, bytes = 0;
  const char* reason = nullptr;

  bool prepare(const std::shared_ptr<const Dvec>& c, const std::shared_ptr<const Matrix>& f,
               bool fold, size_t ndet, size_t p, size_t nstates, size_t ijmax) {
    if (!cas_response::enabled()) return false;
    if (reason)
      return !states.empty() && ci == c && fock == f && folded == fold && states.size() == nstates;

    reason = "size";
    const size_t limit = std::numeric_limits<int>::max();
    if (!ndet || !p || !nstates || ndet > limit || p > limit || nstates > limit/(p+1)) return false;
    const size_t pairs = p*(p+1)/2, rhs = nstates*(p+1);
    if (pairs > limit || !cas_response::eligible(ndet, rhs, pairs)) return false;
    // Never turn a slabbed calculation into a fully resident calculation.
    // Count both matrices of every state against the CI element budget.
    reason = "host_budget";
    if (ndet > ijmax/2/nstates/pairs) return false;
    const size_t words = 2*nstates*ndet*pairs;
    const auto& cfg = smith_opt::active_config();
    const size_t available = smith_opt::state_memory_budget_bytes(
        cfg, smith_opt::StateMemoryPhase::CIContract);
    if (words > available/sizeof(double)/4) return false;
    // Allow one full GEMM scratch allocation in addition to all resident inputs.
    reason = "device_budget";
    if (!cas_response::fits(words + ndet*pairs + (pairs+ndet)*rhs)) return false;
    try {
      states.resize(nstates);
    } catch (const std::bad_alloc&) {
      reason = "allocation";
      return false;
    }
    ci = c;
    fock = f;
    folded = fold;
    reason = "ok";
    return true;
  }
};

static thread_local CIProjectionCache* projection_cache = nullptr;

CIProjectionBatch::CIProjectionBatch(bool enable) : previous_(projection_cache) {
  if (enable) cache_.reset(new (std::nothrow) CIProjectionCache);
  projection_cache = cache_.get();
}

CIProjectionBatch::~CIProjectionBatch() {
  projection_cache = previous_;
  if (cache_ && cache_->reason)
    std::fprintf(stdout, "CAS_RESPONSE_CI_CACHE built=%zu hits=%zu host_bytes=%zu reason=%s\n",
                 cache_->built, cache_->hits, cache_->bytes, cache_->reason);
}

} }  // namespace bagel::SMITH

namespace {

using Tensor = bagel::SMITH::MSCASPT2::Tensor;
using MultiTensor = bagel::SMITH::MSCASPT2::MultiTensor;
using FlatDeci3 = bagel::SMITH::MSCASPT2::detail::FlatDeci3;
using FactoredSSSRDeci = bagel::SMITH::MSCASPT2::detail::FactoredSSSRDeci;

// Each canonical block multiplies a prefix of the same E panel. Register
// only the longest prefix used on the device, and only if it will be reused.
struct ResponseCISlab {
  std::unique_ptr<cas_response::Immutable> input;

  ResponseCISlab(const double* data, int rows, const csf_ci::CanonicalWeights& w,
                 size_t states, bool direct4) {
    if (!cas_response::enabled()) return;
    const size_t panels = states + (direct4 ? 1 : 0);
    const size_t width = w.bw * panels;
    if (width > static_cast<size_t>(std::numeric_limits<int>::max())) return;
    // The scalar projection uses the entire panel. Traverse the triangular
    // blocks in decreasing prefix order, including any short final block.
    int uses = cas_response::eligible(rows, static_cast<int>(states), static_cast<int>(w.pairs)) ? 1 : 0;
    size_t prefix = uses ? w.pairs : 0;
    for (size_t end = w.p; end && uses < 2;) {
      const size_t begin = (end - 1) / w.bw * w.bw;
      const size_t k = end * (end + 1) / 2;
      if (cas_response::eligible(rows, static_cast<int>((end - begin) * panels), static_cast<int>(k))) {
        prefix = std::max(prefix, k);
        ++uses;
      }
      end = begin;
    }
    if (uses < 2 || !cas_response::fits(rows * prefix + width * (rows + prefix))) return;
    try {
      input.reset(new cas_response::Immutable(data, rows * prefix));
    } catch (const std::bad_alloc&) {
      // Optional registration failed. Keep the original per-product dispatch.
    }
  }
};

#ifdef BAGEL_CUDA
// Append the direct4 column to each CI panel. This keeps the column stride
// constant across all triangular blocks and permits a single final gather.
void pack_projection_weights(const csf_ci::CanonicalWeights& w,
                             const csf_ci::FusedDirect4State* direct,
                             std::vector<double>& packed) {
  auto append = [&](const std::vector<double>& v) {
    packed.insert(packed.end(), v.begin(), v.end());
  };
  packed.clear();
  append(w.zero);
  append(w.one);
  append(w.two_col0);
  for (size_t g=0; g<w.nblocks; ++g) {
    const auto& block=w.two_blocks[g];
    if (!direct) {
      append(block);
      continue;
    }
    const auto& d=direct->plan->blocks[g];
    const size_t cols=d.c1-d.c0, k=d.nrows;
    for (size_t i=0; i<cols; ++i) {
      const auto a=block.begin()+i*k*w.states, b=d.w.begin()+i*k;
      packed.insert(packed.end(),a,a+k*w.states);
      packed.insert(packed.end(),b,b+k);
    }
  }
  append(w.three_col0);
  for (const auto& block : w.three_blocks) append(block);
}
#endif

struct V3CSFCache {
  std::mutex mu;
  std::weak_ptr<const SMITH_Info<double>> info_key;
  std::weak_ptr<const Tensor> v2_key;
  std::weak_ptr<const Tensor> h1_key;
  std::weak_ptr<const Tensor> f1_key;
  std::vector<std::weak_ptr<const Tensor>> t2_keys;
  std::weak_ptr<const Dvec> ci_key;
  std::weak_ptr<const csf_rdm4::Table> table_key;
  int cached_nstates = 0;
  size_t cached_nact = 0;
  size_t cached_rows = 0;
  std::shared_ptr<const std::vector<double>> payload; // [nstates * rows]

  static V3CSFCache& instance() {
    static V3CSFCache inst;
    return inst;
  }

  void clear_locked() {
    info_key.reset();
    v2_key.reset();
    h1_key.reset();
    f1_key.reset();
    t2_keys.clear();
    ci_key.reset();
    table_key.reset();
    cached_nstates = 0;
    cached_nact = 0;
    cached_rows = 0;
    payload.reset();
  }

  std::shared_ptr<const std::vector<double>> lookup(
      const std::shared_ptr<const SMITH_Info<double>>& info,
      const std::shared_ptr<const Tensor>& v2,
      const std::shared_ptr<const Tensor>& h1,
      const std::shared_ptr<const Tensor>& f1,
      const std::vector<std::shared_ptr<MultiTensor>>& t2all,
      const std::shared_ptr<const Dvec>& ci,
      const std::shared_ptr<const csf_rdm4::Table>& table,
      const int nstates, const size_t nact, const size_t rows) {
    std::lock_guard<std::mutex> lk(mu);
    if (!payload) return nullptr;
    auto info_sp = info_key.lock();
    auto v2_sp = v2_key.lock();
    auto h1_sp = h1_key.lock();
    auto f1_sp = f1_key.lock();
    auto ci_sp = ci_key.lock();
    auto tab_sp = table_key.lock();
    if (!info_sp || !v2_sp || !ci_sp || !tab_sp) {
      clear_locked();
      return nullptr;
    }
    if (info_sp != info || v2_sp != v2 || h1_sp != h1 || f1_sp != f1 ||
        ci_sp != ci || tab_sp != table ||
        cached_nstates != nstates || cached_nact != nact || cached_rows != rows ||
        static_cast<int>(t2_keys.size()) != nstates || static_cast<int>(t2all.size()) < nstates)
      return nullptr;
    for (int k = 0; k < nstates; ++k) {
      auto tk = t2_keys[k].lock();
      if (!tk || !t2all[k] || tk != t2all[k]->at(k)) {
        if (!tk) clear_locked();
        return nullptr;
      }
    }
    return payload;
  }

  void store(
      const std::shared_ptr<const SMITH_Info<double>>& info,
      const std::shared_ptr<const Tensor>& v2,
      const std::shared_ptr<const Tensor>& h1,
      const std::shared_ptr<const Tensor>& f1,
      const std::vector<std::shared_ptr<MultiTensor>>& t2all,
      const std::shared_ptr<const Dvec>& ci,
      const std::shared_ptr<const csf_rdm4::Table>& table,
      const int nstates, const size_t nact, const size_t rows,
      std::shared_ptr<const std::vector<double>> data) {
    std::lock_guard<std::mutex> lk(mu);
    info_key = info;
    v2_key = v2;
    h1_key = h1;
    f1_key = f1;
    t2_keys.resize(nstates);
    for (int k = 0; k < nstates; ++k)
      t2_keys[k] = t2all[k]->at(k);
    ci_key = ci;
    table_key = table;
    cached_nstates = nstates;
    cached_nact = nact;
    cached_rows = rows;
    payload = std::move(data);
  }
};

FlatDeci3 adjoint_flat_deci3(const FlatDeci3& src, const size_t nact) {
  FlatDeci3 dst;
  dst.d0 = src.d0;
  const size_t p = nact * nact;
  const size_t p2 = p * p;
  const size_t p3 = p2 * p;
  dst.d1.resize(p);
  dst.d2.resize(p2);
  dst.d3.resize(p3);
  if (p == 0) return dst;
  std::vector<size_t> swap1(p);
  for (size_t q = 0; q < nact; ++q)
    for (size_t r = 0; r < nact; ++r)
      swap1[r + nact * q] = q + nact * r;
  for (size_t a = 0; a < p; ++a)
    dst.d1[a] = src.d1[swap1[a]];
  for (size_t b = 0; b < p; ++b) {
    const size_t sb = swap1[b];
    const double* const srow = src.d2.data() + p * sb;
    double* const drow = dst.d2.data() + p * b;
    for (size_t a = 0; a < p; ++a)
      drow[a] = srow[swap1[a]];
  }
  const double* const sp = src.d3.data();
  double* const dp = dst.d3.data();
  for (size_t c = 0; c < p; ++c) {
    const size_t sc = swap1[c];
    for (size_t b = 0; b < p; ++b) {
      const size_t sb = swap1[b];
      const double* const srow = sp + p * (sb + p * sc);
      double* const drow = dp + p * (b + p * c);
      for (size_t a = 0; a < p; ++a)
        drow[a] = srow[swap1[a]];
    }
  }
  return dst;
}

// L1-tiled linear combination of StateRdmCache singles D(s) = E_ij |C_s>:
// out_first[idx] = sum_n coeffs[n] * cache.d_ptr(n)[idx] (zero table->first CSR work!).
void combine_cached_first(
    const csf_rdm4::StateRdmCache& cache, const int nstates,
    const double* const coeffs, std::vector<double>& out_first) {
  const size_t total = cache.rows * cache.p;
  out_first.resize(total);
  std::vector<int> nz_states;
  nz_states.reserve(static_cast<size_t>(nstates));
  for (int n = 0; n < nstates; ++n)
    if (coeffs[n] != 0.0) nz_states.push_back(n);
  if (nz_states.empty()) {
    std::fill(out_first.begin(), out_first.end(), 0.0);
    return;
  }
  constexpr size_t TILE = 256;
  const size_t ntiles = (total + TILE - 1) / TILE;
  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && total >= 16384)
#endif
  for (size_t t = 0; t < ntiles; ++t) {
    const size_t i0 = t * TILE;
    const size_t len = std::min<size_t>(TILE, total - i0);
    double* const dst = out_first.data() + i0;
    {
      const int st0 = nz_states[0];
      const double c0 = coeffs[st0];
      const double* const s0 = cache.d_ptr(st0) + i0;
      for (size_t i = 0; i < len; ++i) dst[i] = c0 * s0[i];
    }
    for (size_t k = 1; k < nz_states.size(); ++k) {
      const int st = nz_states[k];
      const double ck = coeffs[st];
      const double* const sk = cache.d_ptr(st) + i0;
      for (size_t i = 0; i < len; ++i) dst[i] += ck * sk[i];
    }
  }
}

struct PackedCIDensities {
  Matrix two, three, one;
  std::vector<double> zero;

  PackedCIDensities(size_t p, size_t states, bool alloc_three = true)
    : two(p*(p+1)/2, (p+1)*states, true),
      three(alloc_three ? p*(p+1)/2 : 0, alloc_three ? (p+1)*states : 0, true),
      one(p, states, true), zero(states, 0.0) {}
};

// Precomputed CSR graph for folding Fock correction from W3 into W2 (built once per do_rdm_deriv).
struct FockFoldCSR {
  size_t pairs = 0;
  std::vector<size_t> starts;
  std::vector<size_t> sources;
  std::vector<double> values;

  static FockFoldCSR build(const Matrix& fock) {
    FockFoldCSR csr;
    const int n = static_cast<int>(fock.ndim());
    const int p = n * n;
    csr.pairs = static_cast<size_t>(p) * (static_cast<size_t>(p) + 1) / 2;
    csr.starts.assign(csr.pairs + 1, 0);
    for (int ij = 0; ij < p; ++ij)
      for (int kl = ij; kl < p; ++kl) {
        const int k = kl % n;
        for (int m = 0; m < n; ++m)
          ++csr.starts[ci_deriv::column(ij, k + m * n, p) + 1];
      }
    for (size_t q = 0; q < csr.pairs; ++q) csr.starts[q + 1] += csr.starts[q];
    std::vector<size_t> cursor(csr.starts);
    csr.sources.resize(csr.starts.back());
    csr.values.resize(csr.starts.back());
    for (int ij = 0; ij < p; ++ij)
      for (int kl = ij; kl < p; ++kl) {
        const int k = kl % n, l = kl / n;
        const size_t source = ci_deriv::pair_row(ij, p) + static_cast<size_t>(kl - ij);
        for (int m = 0; m < n; ++m) {
          const size_t edge = cursor[ci_deriv::column(ij, k + m * n, p)]++;
          csr.sources[edge] = source;
          csr.values[edge] = fock.element(l, m);
        }
      }
    return csr;
  }
};

void fold_fock_correction(PackedCIDensities& weights, const FockFoldCSR& csr,
                          const int diag_state, const size_t panel_w) {
  const size_t pairs = weights.two.ndim();
  const size_t rhs = weights.two.mdim();
  const size_t u_begin = (diag_state >= 0) ? (static_cast<size_t>(diag_state) * panel_w) : 0;
  const size_t u_end = (diag_state >= 0) ? std::min(rhs, u_begin + panel_w) : rhs;
  if (u_begin >= u_end || pairs == 0) return;
  const size_t n_cols = u_end - u_begin;
  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && pairs * n_cols >= 16384)
#endif
  for (size_t u = u_begin; u < u_end; ++u) {
    double* w2 = weights.two.element_ptr(0, u);
    const double* w3 = weights.three.element_ptr(0, u);
    for (size_t q = 0; q < pairs; ++q) {
      double sum = w2[q];
      for (size_t edge = csr.starts[q]; edge < csr.starts[q + 1]; ++edge)
        sum -= csr.values[edge] * w3[csr.sources[edge]];
      w2[q] = sum;
    }
  }
}

// The first column per target projects directly onto the CI derivative.
// The next a^2 columns are the matrix contracted with E_ij links.
// Returns true if den4 had any non-zero entry (when false, w.three columns stay identically zero).
bool pack_ci_density_raw(PackedCIDensities& w, const int state, const Matrix& fock,
                         const double den0, const double* const d1p, const double* const d2p,
                         const double* const d3p, const double* const d4p,
                         const size_t n, const double scale = 1.0) {
  const size_t p = n * n, cols = p * p, n5 = cols * n, n6 = n5 * n;
  if (scale == 0.0) return false;
  bool den4_nonzero = false;
  if (d4p != nullptr) {
    for (size_t idx = 0; idx < n6; ++idx) {
      if (d4p[idx] != 0.0) {
        den4_nonzero = true;
        break;
      }
    }
  }

  std::vector<double> den3f_buf;
  const double* den3f_ptr = d3p;
  double d3_scale = scale;
  if (den4_nonzero) {
    den3f_buf.resize(n6);
    for (size_t idx = 0; idx < n6; ++idx)
      den3f_buf[idx] = scale * d3p[idx];
    cas_response::gemm("N", "T", n5, n, n, -scale, d4p, n5, fock.data(), n, 1.0, den3f_buf.data(), n5, "ci");
    den3f_ptr = den3f_buf.data();
    d3_scale = 1.0;
  }

  std::vector<double> scalar2(cols);
  for (size_t idx = 0; idx < cols; ++idx)
    scalar2[idx] = scale * d2p[idx];
  for (size_t r = 0; r < n; ++r) {
    for (size_t m = 0; m < n; ++m) {
      for (size_t l = 0; l < n; ++l) {
        double* const s2 = scalar2.data() + n * (l + n * (m + n * r));
        for (size_t j = 0; j < n; ++j) {
          const double* const d3a = den3f_ptr + n * (j + n * (j + n * (l + n * (m + n * r))));
          const size_t base_b = m + n * (j + n * (n * (l + n * (j + n * r))));
          if (d3_scale == 1.0) {
            for (size_t i = 0; i < n; ++i)
              s2[i] -= d3a[i] + den3f_ptr[base_b + p * i];
          } else {
            for (size_t i = 0; i < n; ++i)
              s2[i] -= d3_scale * (d3a[i] + den3f_ptr[base_b + p * i]);
          }
        }
      }
    }
  }

  std::vector<double> scalar3;
  if (den4_nonzero) {
    scalar3.assign(cols, 0.0);
    for (size_t j = 0; j < n; ++j) {
      for (size_t r = 0; r < n; ++r) {
        for (size_t m = 0; m < n; ++m) {
          for (size_t l = 0; l < n; ++l) {
            double* const s3 = scalar3.data() + n * (l + n * (m + n * r));
            const size_t base_a = j + n * (r + n * (n * (l + n * (m + n * j))));
            const double* const d4b = d4p + n * (l + n * (j + n * (r + n * (m + n * j))));
            for (size_t i = 0; i < n; ++i)
              s3[i] -= scale * (d4p[base_a + p * i] + d4b[i]);
          }
        }
      }
    }
  }

  w.zero[state] = scale * den0;
  double* const w1 = w.one.element_ptr(0, state);
  for (size_t idx = 0; idx < p; ++idx)
    w1[idx] = scale * d1p[idx];

  const size_t base = static_cast<size_t>(state) * (p + 1);
  // Column u == 0 (scalar2 -> w.two, scalar3 -> w.three)
  {
    double* const w2 = w.two.element_ptr(0, base);
    const double* const a = scalar2.data();
    if (den4_nonzero) {
      double* const w3 = w.three.element_ptr(0, base);
      const double* const b = scalar3.data();
      size_t row = 0;
      for (size_t ij = 0; ij < p; ++ij) {
        for (size_t kl = ij; kl < p; ++kl, ++row) {
          const size_t first = kl + ij * p, second = ij + kl * p;
          if (kl != ij) {
            w2[row] = a[first] + a[second];
            w3[row] = b[first] + b[second];
          } else {
            w2[row] = a[first];
            w3[row] = b[first];
          }
        }
      }
    } else {
      size_t row = 0;
      for (size_t ij = 0; ij < p; ++ij) {
        for (size_t kl = ij; kl < p; ++kl, ++row) {
          const size_t first = kl + ij * p, second = ij + kl * p;
          w2[row] = (kl != ij) ? (a[first] + a[second]) : a[first];
        }
      }
    }
  }

  // Columns u = 1..p for w.two: cache-tiled stride-1 reads from den3f (p fastest) and stride-1 writes to w.two.
  {
    constexpr size_t BR = 64;
    std::vector<double> tile(BR * p);
    const size_t pairs = w.two.ndim();
    double* const w2_base = w.two.element_ptr(0, base + 1);
    size_t row_start = 0;
    size_t cur_ij = 0, cur_kl = 0;
    while (row_start < pairs) {
      const size_t rc = std::min(BR, pairs - row_start);
      for (size_t r = 0; r < rc; ++r) {
        const size_t first = cur_kl + cur_ij * p;
        const double* const src1 = den3f_ptr + first * p;
        double* const tdst = tile.data() + r * p;
        if (cur_kl != cur_ij) {
          const size_t second = cur_ij + cur_kl * p;
          const double* const src2 = den3f_ptr + second * p;
          if (d3_scale == 1.0) {
            for (size_t u0 = 0; u0 < p; ++u0)
              tdst[u0] = src1[u0] + src2[u0];
          } else {
            for (size_t u0 = 0; u0 < p; ++u0)
              tdst[u0] = d3_scale * (src1[u0] + src2[u0]);
          }
        } else {
          if (d3_scale == 1.0) {
            std::copy_n(src1, p, tdst);
          } else {
            for (size_t u0 = 0; u0 < p; ++u0)
              tdst[u0] = d3_scale * src1[u0];
          }
        }
        ++cur_kl;
        if (cur_kl == p) {
          ++cur_ij;
          cur_kl = cur_ij;
        }
      }
      for (size_t u0 = 0; u0 < p; ++u0) {
        double* const dst = w2_base + u0 * pairs + row_start;
        for (size_t r = 0; r < rc; ++r)
          dst[r] = tile[r * p + u0];
      }
      row_start += rc;
    }
  }

  // Columns u = 1..p for w.three (only when den4_nonzero).
  if (den4_nonzero) {
    for (size_t u = 1; u <= p; ++u) {
      double* const w3 = w.three.element_ptr(0, base + u);
      const double* const b = d4p + (u - 1) * cols;
      size_t row = 0;
      for (size_t ij = 0; ij < p; ++ij) {
        for (size_t kl = ij; kl < p; ++kl, ++row) {
          const size_t first = kl + ij * p, second = ij + kl * p;
          w3[row] = scale * ((kl != ij) ? (b[first] + b[second]) : b[first]);
        }
      }
    }
  }

  return den4_nonzero;
}

bool pack_ci_density(PackedCIDensities& w, int state, const Matrix& fock,
                     double den0, const RDM<1>& den1, const RDM<2>& den2,
                     const RDM<3>& den3, const RDM<3>& den4) {
  return pack_ci_density_raw(w, state, fock, den0, den1.data(), den2.data(),
                             den3.data(), den4.data(), den1.norb(), 1.0);
}

// Apply the transpose excitation links. A determinant slice can contribute
// outside itself, so parallel ownership is by target state, not by slice.
void scatter_ci_derivative(const Determinants& det, size_t offset, size_t count, const double* dt,
                           double factor, double* target) {
  const int n = det.norb(), p = n*n;
  const size_t lenb = det.lenb(), end = offset+count;
  for (int ij = 0; ij < p; ++ij) {
    const double* input = dt + ij*count;
    const int i = ij%n, j = ij/n;
    for (const auto& link : det.phia(i,j)) {
      const size_t src = size_t(link.target)*lenb, dest = size_t(link.source)*lenb;
      const size_t first = max(src,offset), last = min(src+lenb,end);
      const double weight = factor*link.sign;
      for (size_t d = first; d < last; ++d)
        target[dest+(d-src)] += weight*input[d-offset];
    }
    const auto& links = det.phib(i,j);
    for (size_t ia = offset/lenb; ia < (end+lenb-1)/lenb; ++ia) {
      const size_t base = ia*lenb;
      if (base >= offset && base+lenb <= end) {
        const double* src = input + (base-offset);
        for (const auto& link : links)
          target[base+link.source] += factor*link.sign*src[link.target];
      } else {
        for (const auto& link : links) {
          const size_t d = base + link.target;
          if (d >= offset && d < end)
            target[base+link.source] += factor*link.sign*input[d-offset];
        }
      }
    }
  }
}

bool weights_three_is_diagonal_only(const PackedCIDensities& w, const int diag_state, const size_t norb2) {
  const size_t states = w.zero.size();
  if (diag_state < 0 || static_cast<size_t>(diag_state) >= states) return false;
  const size_t panel_w = norb2 + 1;
  const size_t pairs = w.three.ndim();
  for (size_t st = 0; st < states; ++st) {
    if (static_cast<int>(st) == diag_state) continue;
    const double* p = w.three.element_ptr(0, st * panel_w);
    const size_t n = pairs * panel_w;
    for (size_t i = 0; i < n; ++i)
      if (p[i] != 0.0) return false;
  }
  return true;
}

void contract_ci_chunk(size_t offset, size_t count, double factor, const Civec& ket,
                       const Dvec& d1, const Matrix& d2f, const Matrix& fock,
                       const PackedCIDensities& weights, Dvec& ci_deriv, bool fold_fock,
                       const int diagonal_state, CIProjectionCache* cache, size_t state) {
  const auto& det = *d1.det();
  // Only these two left operands are target-independent. The density weights,
  // one-body projection and scatter below are evaluated for every target.
  CIProjectionCache::Panels packed;
  if (cache && !cache->states.empty() && cache->states[state]) {
    packed = cache->states[state]->panels;
    ++cache->hits;
  } else {
    packed = ci_deriv::packed_derivatives(d1, offset, count, d2f, fock, fold_fock);
    if (cache && !cache->states.empty()) {
      try {
        cache->states[state].reset(new CIProjectionCache::Entry(packed));
        ++cache->built;
        cache->bytes += (packed.first->size() + packed.second->size()) * sizeof(double);
      } catch (const std::bad_alloc&) {
        cache->states.clear();
        cache->reason = "allocation";
      }
    }
  }
  const int p = d1.ij(), states = weights.zero.size();
  const int pairs = weights.two.ndim();
  const size_t rhs = weights.two.mdim();
  const size_t panel_w = static_cast<size_t>(p) + 1;
  Matrix product(count, rhs, true);
  if (diagonal_state >= 0 && diagonal_state < states) {
    for (size_t first = 0; first < rhs; ) {
      const int width = std::min<size_t>(rhs - first, std::numeric_limits<int>::max());
      cas_response::gemm("N", "N", count, width, pairs, 1.0, packed.first->data(), count,
             weights.two.element_ptr(0, first), pairs, 0.0, product.element_ptr(0, first), count, "ci");
      first += width;
    }
    const size_t diag_col = static_cast<size_t>(diagonal_state) * panel_w;
    cas_response::gemm("N", "N", count, panel_w, pairs, 1.0, packed.second->data(), count,
           weights.three.element_ptr(0, diag_col), pairs, 1.0, product.element_ptr(0, diag_col), count, "ci");
  } else {
    // Use the same dispatcher for both products in the generated projection.
    const auto dgemm_ = [](const char* ta, const char* tb, int m, int n, int k,
                           double alpha, const double* a, int lda, const double* b,
                           int ldb, double beta, double* c, int ldc) {
      cas_response::gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, "ci");
    };
    #include <src/smith/caspt2/ci_deriv_gemms.inc>
  }
  // The first column in each target panel also receives its one-body projection.
  for (int m = 0; m < states; ++m)
    ci_deriv::project_columns(count, p, d1.data()+offset, det.size(), weights.one.element_ptr(0,m), true,
                              product.element_ptr(0,size_t(m)*(p+1)));
  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && count*p >= 16384)
#endif
  for (int m = 0; m < states; ++m) {
    const double* scalar = product.element_ptr(0,size_t(m)*(p+1));
    double* result = ci_deriv.data(m)->data();
    for (size_t d = 0; d < count; ++d)
      result[offset+d] += factor*(scalar[d] + weights.zero[m]*ket.data()[offset+d]);
    scatter_ci_derivative(det, offset, count, scalar+count, factor, result);
  }
}

} // namespace

void MSCASPT2::MSCASPT2::do_rdm_deriv(double factor) {
  Timer timer(1);
  const int nstates = info_->ciwfn()->nstates();
  const auto factored = ::bagel::SMITH::MSCASPT2::detail::get_factored_sssr_deci(this);

  std::shared_ptr<Vec<double>> den0cirdm;
  std::shared_ptr<VecRDM<1>> den1cirdm;
  std::shared_ptr<VecRDM<2>> den2cirdm;
  std::shared_ptr<VecRDM<3>> den3cirdm;
  std::shared_ptr<VecRDM<3>> den4cirdm;
  auto ensure_denci = [&]() {
    if (!den0cirdm)
      tie(den0cirdm, den1cirdm, den2cirdm, den3cirdm, den4cirdm) = feed_denci();
  };
  if (!factored)
    ensure_denci();

  auto* native = native_csf::current();
  if (!native) ci_deriv_ = make_shared<Dvec>(info_->ref()->ciwfn()->det(), nstates);
  const size_t nact  = info_->nact();
  const size_t norb2 = nact * nact;
  const size_t ndet = info_->ref()->ciwfn()->det()->size();
  const size_t ijmax = info_->cimaxchunk();
  if (!ijmax || !ndet || !norb2 || norb2 > std::numeric_limits<size_t>::max()/ndet/norb2)
    throw std::overflow_error("invalid CI derivative workspace extent");
  const size_t ijnum = ndet * norb2 * norb2;
  const size_t requested_passes = ndet < 1000 ? 1 : ((mpi__->size() > ((ijnum-1) / ijmax + 1)) && (mpi__->size() != 1)) ? mpi__->size() : (ijnum - 1) / ijmax + 1;
  // Each compact GEMM has a determinant row count and leading dimension
  // representable by the configured LP64 BLAS, even with a large cimaxchunk.
  const size_t max_blas_rows = std::numeric_limits<int>::max();
  const size_t npass = std::max(requested_passes, (ndet-1)/max_blas_rows+1);
  const size_t nsize = (ndet - 1) / npass + 1;

  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  const std::string& mode = opt_cfg.ci_derivative;
  const bool fold_fock = opt_cfg.ci_fock_fold && mode == "packed";
  const std::string csf_mode = native ? "1" : opt_cfg.ci_csf;
  const FockFoldCSR fock_csr = fold_fock ? FockFoldCSR::build(*fockact_) : FockFoldCSR();
  // The same packed densities serve the determinant backend across all row slabs of a bra.
  auto make_weights = [&](int nst, bool fold, int& diag_state_out) {
    ensure_denci();
    std::unique_ptr<PackedCIDensities> weights(new PackedCIDensities(norb2, nstates));
    bool offdiag_three_zero = true;
    for (int mst = 0; mst < nstates; ++mst) {
      const bool d4_nz = pack_ci_density(*weights, mst, *fockact_, *den0cirdm->at(nst, mst), *den1cirdm->at(nst, mst),
                                         *den2cirdm->at(nst, mst), *den3cirdm->at(nst, mst), *den4cirdm->at(nst, mst));
      if (mst != nst && d4_nz)
        offdiag_three_zero = false;
    }
    const bool use_diag_only = opt_cfg.ci_three_diagonal && info_->sssr() &&
        (offdiag_three_zero || weights_three_is_diagonal_only(*weights, nst, norb2));
    diag_state_out = use_diag_only ? nst : -1;
    if (fold)
      fold_fock_correction(*weights, fock_csr, diag_state_out, norb2 + 1);
    return weights;
  };
  auto make_canonical_weights = [&](int nst) {
    ensure_denci();
    const size_t n6 = norb2 * norb2 * norb2;
    bool any_d4_nz = false;
    bool offdiag_d4_zero = true;
    std::vector<uint8_t> mst_d4_nz(static_cast<size_t>(nstates), 0);
    for (int mst = 0; mst < nstates; ++mst) {
      const double* const d4p = den4cirdm->at(nst, mst)->data();
      for (size_t i = 0; i < n6; ++i) {
        if (d4p[i] != 0.0) {
          mst_d4_nz[static_cast<size_t>(mst)] = 1;
          any_d4_nz = true;
          if (mst != nst) offdiag_d4_zero = false;
          break;
        }
      }
    }
    const int diag_state = (any_d4_nz && opt_cfg.ci_three_diagonal && info_->sssr() && offdiag_d4_zero) ? nst : -1;
    std::unique_ptr<csf_ci::CanonicalWeights> weights(
        new csf_ci::CanonicalWeights(nact, static_cast<size_t>(nstates), any_d4_nz, diag_state));
    for (int mst = 0; mst < nstates; ++mst) {
      csf_ci::pack_ci_density_canonical_hi_outer(
          *weights, static_cast<size_t>(mst), *fockact_,
          *den0cirdm->at(nst, mst),
          den1cirdm->at(nst, mst)->data(),
          den2cirdm->at(nst, mst)->data(),
          den3cirdm->at(nst, mst)->data(),
          mst_d4_nz[static_cast<size_t>(mst)] ? den4cirdm->at(nst, mst)->data() : nullptr,
          1.0);
    }
    return weights;
  };
  std::shared_ptr<Dvec> csf_check;
  if (csf_mode!="0") {
    const char* path = !opt_cfg.ci_csf_table.empty() ? opt_cfg.ci_csf_table.c_str()
        : (!opt_cfg.rdm4_csf_table.empty() ? opt_cfg.rdm4_csf_table.c_str() : nullptr);
    if (native) path=native->table_path.c_str();
    const auto det=info_->ref()->ciwfn()->det();
    const auto ci=info_->ref()->civectors();
    std::string reason;
    std::shared_ptr<const csf_rdm4::Table> table;
    if (mpi__->size()!=1) reason="requires single MPI rank";
    else if (mode!="packed") reason="requires packed weights";
    else if (!csf_rdm4::supported_spin(det->nspin())) reason="unsupported CSF spin sector";
    else if (!path || !*path) reason="no CSF table";
    else {
      try {
        table=csf_rdm4::load(path,nact,det->nelea(),det->neleb(),ndet);
      } catch (const std::invalid_argument& e) {
        reason=e.what();
      }
    }
    std::shared_ptr<const csf_rdm4::StateRdmCache> rdm_cache;
    bool use_rdm_cache = false;
    std::vector<std::vector<double>> projected(nstates);
    std::vector<const double*> c_ptrs(static_cast<size_t>(nstates), nullptr);
    double max_residual=0.0;
    csf_ci::RowPlan row_plan;
    size_t action_words=0, audit_words=0;
    const bool check_projection=opt_cfg.gpu_verify || cas_response::verify_enabled();
    if (table) {
      const size_t rows=table->ncsf();
      const size_t pairs=norb2*(norb2+1)/2, rhs=size_t(nstates)*(norb2+1);
      // The CI work budget covers the slab and CI-row panels. The operator
      // table and packed density weights have their own lifetimes.
      if (rows>max_blas_rows || pairs>max_blas_rows || rhs>max_blas_rows)
        reason="LP64 extent";
      else {
        row_plan=csf_ci::plan_rows(rows,norb2,nstates,nsize,ijmax);
        if (!row_plan.slab) reason="CI row workspace limit";
        if (row_plan.streamed && row_plan.slab && check_projection && cas_response::enabled()) {
          // Host replay needs the downloaded image, its copy and a
          // reference, each including the optional direct4 output.
          const size_t extra=3*(rows*std::max(2,nstates)+norb2);
          if (extra<ijmax) {
            const auto smaller=csf_ci::plan_rows(rows,norb2,nstates,nsize,ijmax-extra);
            if (smaller.slab) {
              audit_words=extra;
              row_plan=smaller;
            }
          }
        } else if (row_plan.streamed && row_plan.slab && projection_cache && factored &&
            nstates>=2 && nstates<=64 && rows<=ijmax/2/nstates &&
            opt_cfg.state_memory_auto && !opt_cfg.state_memory_mb_set &&
            !opt_cfg.state_teams && !opt_cfg.state_inner_threads &&
            opt_cfg.gpu_subspace && opt_cfg.gpu_residual && cas_response::enabled()) {
          // Charge both the saved force and complementary NAC action to
          // the row budget, including on host fallback.
          const size_t extra=2*rows*nstates;
          const auto smaller=csf_ci::plan_rows(rows,norb2,nstates,nsize,ijmax-extra);
          if (smaller.slab==row_plan.slab) {
            action_words=extra;
            row_plan=smaller;
          }
        }
      }
      if (row_plan.streamed && !action_words && projection_cache) {
        // The response session may have failed since the last target.
        // Return its storage before using all of ijmax for host replay.
        std::vector<double>().swap(projection_cache->adjoint);
        projection_cache->d3.reset();
        projection_cache->action_v3.reset();
        projection_cache->action_fock.reset();
      }
      rdm_cache = csf_ci::StateRdmCacheRegistry::instance().lookup(ci, fockact_);
      use_rdm_cache = reason.empty() && rdm_cache && rdm_cache->table == table &&
          rdm_cache->rows == rows && rdm_cache->n == nact &&
          rdm_cache->p == norb2 && rdm_cache->nstates == nstates;
      if (use_rdm_cache && native) {
        for (int s=0; s<nstates; ++s)
          c_ptrs[static_cast<size_t>(s)] = rdm_cache->c_ptr(s);
      } else {
        for (int s=0; s<nstates && reason.empty(); ++s) {
          const double residual=table->project(ci->data(s)->data(),projected[s]);
          if (!(residual<=1.0e-8)) {
            reason="reference outside requested CSF space";
            std::fprintf(stdout,"CI CSF projection rejected: state=%d residual=%.12e\n",s,residual);
          }
          max_residual=std::max(max_residual,residual);
          c_ptrs[static_cast<size_t>(s)] = use_rdm_cache ? rdm_cache->c_ptr(s) : projected[s].data();
        }
      }
    }
    if (!reason.empty()) {
      if (native || csf_mode=="check") throw std::runtime_error("cannot check CSF CI derivative: "+reason);
      std::cout << "    * CI CSF determinant fallback: " << reason << std::endl;
    } else {
      const size_t rows=table->ncsf(), slab=row_plan.slab;
      if (row_plan.streamed)
        std::printf("CI CSF rows: outer=%zu slab=%zu singles=%zu words=%zu budget=%zu action_words=%zu audit_words=%zu\n",
                    row_plan.outer,slab,row_plan.cache,row_plan.words+action_words+audit_words,ijmax,
                    action_words,audit_words);
      std::vector<double> sum(rows*nstates,0.0);
      auto gemm=[](int m,int n,int k,const double* a,const double* b,double beta,double* c,int ldc) {
        cas_response::gemm("N","N",m,n,k,1.0,a,m,b,k,beta,c,ldc, "ci");
      };
      // One streamed projection owns the row budget. Parallelize the
      // interior CSR operations and keep the response session on its owner.
      const bool can_csf_par = !row_plan.streamed && ::bagel::smith_opt::can_parallel_local_states(opt_cfg, nstates);
      auto contract = [&](const double* ket, const csf_ci::CanonicalWeights& w, size_t chunk,
                          double scale, double* out, const double* first, const double* second,
                          const csf_ci::FusedDirect4State* direct) {
        if (row_plan.streamed)
          csf_ci::contract_rows<ResponseCISlab>(
              *table,ket,*fockact_,w,row_plan,scale,out,gemm,first,second,direct);
        else
          csf_ci::contract_canonical<ResponseCISlab>(
              *table,ket,*fockact_,w,chunk,scale,out,gemm,first,second,direct);
      };
      const size_t pairs = norb2 * (norb2 + 1) / 2;

      if (factored && factored->deci3_rdm && factored->nstates == nstates && factored->nact == nact) {
        // Exact O(N^2) -> O(N) factored SS-SR CSF contraction with Wave 5C:
        //   1. StateRdmCache reuse (zero project/first/second_fock CSR)
        //   2. A2 exact 3-pair canonical normal-ordered hi-outer adjoint (~2.7-2.85x DGEMM cut)
        //   3. Fused direct4 + CI_contr sharing hot E_hi slabs in Stage A
        constexpr size_t max_v3_cache_bytes = 64ull * 1024ull * 1024ull;
        const size_t v3_bytes = rows * static_cast<size_t>(nstates) * sizeof(double);
        const bool can_cache_v3 = (v3_bytes <= max_v3_cache_bytes);
        std::shared_ptr<const std::vector<double>> v3_cached;
        if (can_cache_v3)
          v3_cached = V3CSFCache::instance().lookup(info_, v2_, h1_, f1_, t2all_, ci, table, nstates, nact, rows);

        auto* fused_d4_ctx = factored->fused_direct4;
        const bool do_fused_d4 = (fused_d4_ctx != nullptr &&
            fused_d4_ctx->four_weights != nullptr &&
            fused_d4_ctx->rdm2_diag != nullptr &&
            fused_d4_ctx->rdm3_diag != nullptr &&
            static_cast<int>(fused_d4_ctx->four_weights->size()) == nstates &&
            static_cast<int>(fused_d4_ctx->rdm2_diag->size()) == nstates &&
            static_cast<int>(fused_d4_ctx->rdm3_diag->size()) == nstates);
        if (do_fused_d4) {
          fused_d4_ctx->actions.resize(static_cast<size_t>(nstates));
          for (int m = 0; m < nstates; ++m)
            fused_d4_ctx->actions[static_cast<size_t>(m)] = make_shared<RDM<1>>(nact);
        }

        std::fprintf(stdout,"CI CSF gradient: det=%zu csf=%zu states=%d slab=%zu projection_max=%.12e check=%d factored=1 canonical=1 rdm_cache=%s fused_d4=%d v3_cache=%s\n",
                     ndet,rows,nstates,slab,max_residual,csf_mode=="check",
                     use_rdm_cache ? "hit" : "miss", do_fused_d4 ? 1 : 0,
                     v3_cached ? "hit" : (can_cache_v3 ? "miss" : "bypass"));

        const bool is_force = (factored->targetJ == factored->targetI);
        const bool add_imag = info_->shift_imag() && info_->shift() != 0.0;
        const size_t n4 = norb2 * norb2, n6 = n4 * norb2;
        const auto& d3_all = *factored->deci3_rdm;
        shared_ptr<vector<double>> v3_built;
        if (!v3_cached)
          v3_built = make_shared<vector<double>>(rows * static_cast<size_t>(nstates), 0.0);

        // A response session belongs to one thread. Run the resident graph
        // on its owner and keep the full worker budget for host packing.
        bool device_projection=false;
#ifdef BAGEL_CUDA
        cas_response::CIProjection projection;
        std::vector<double> packed_weights, projected_ci;
        if ((use_rdm_cache || row_plan.streamed) && (!row_plan.streamed || !check_projection || audit_words) &&
            !opt_cfg.state_teams && !opt_cfg.state_inner_threads &&
            opt_cfg.gpu_subspace && opt_cfg.gpu_residual && cas_response::enabled()) {
          const auto& ops=table->excitations();
          if (projection_cache && projection_cache->rdm!=rdm_cache) {
            projection_cache->inputs.reset();
            projection_cache->d3.reset();
            projection_cache->rdm=rdm_cache;
          }
          device_projection=projection.attach(nact, rows, slab,
              smith_opt::mib_to_bytes_clamped(opt_cfg.gpu_device_mib),
              ops.offsets, ops.columns, ops.values, opt_cfg.iteration_moduli==14,
              projection_cache ? &projection_cache->inputs : nullptr,
              use_rdm_cache ? &rdm_cache->df_all : nullptr, row_plan.streamed ? row_plan.outer : 0);
        }
#endif
        auto project_ci = [&](const double* ket, const csf_ci::CanonicalWeights& w, size_t chunk,
                              double scale, double* out, const double* first, const double* second,
                              const csf_ci::FusedDirect4State* direct, bool device_only=false) {
          auto host=[&](double f, double* dst, const csf_ci::FusedDirect4State* d4) {
            contract(ket,w,chunk,f,dst,first,second,d4);
          };
#ifdef BAGEL_CUDA
          if (device_projection && (row_plan.streamed || first) &&
              (!w.has_three || ((row_plan.streamed || second) && w.diag_state==0))) {
            try {
              pack_projection_weights(w,direct,packed_weights);
              if (row_plan.streamed)
                device_projection=projection.project_rows(w.states,w.bw,direct!=nullptr,ket,
                    w.has_three ? fockact_->data() : nullptr,packed_weights,projected_ci);
              else
                device_projection=projection.project(w.states,w.bw,direct!=nullptr,ket,first,
                    w.has_three ? second : nullptr,packed_weights,projected_ci);
              // The device checks each new mixed-product shape against
              // native FP64 and rejects nonfinite final vectors. Full CPU
              // replay of E slabs, projection and direct4 is diagnostic.
              if (device_projection && check_projection) {
                std::vector<double> check(projected_ci.size(),0.);
                csf_ci::FusedDirect4State audit_d4;
                if (direct) {
                  audit_d4.plan=direct->plan;
                  audit_d4.out_p=check.data()+rows*w.states;
                }
                cas_response::HostCheck use_cpu;
                host(1.,check.data(),direct ? &audit_d4 : nullptr);
                device_projection=projection.compare(projected_ci,check);
              }
              if (device_projection) {
                for (size_t i=0; i<rows*w.states; ++i) out[i]+=scale*projected_ci[i];
                if (direct)
                  for (size_t i=0; i<norb2; ++i) direct->out_p[i]+=projected_ci[rows*w.states+i];
                return true;
              }
            } catch (const std::bad_alloc&) {
              device_projection=false;
            }
          }
          if (row_plan.streamed) {
            std::vector<double>().swap(projected_ci);
            std::vector<double>().swap(packed_weights);
          }
#endif
          if (device_only) return false;
          host(scale,out,direct);
          return true;
        };

        const size_t stage_a_panels = v3_cached ? 1 : 2;
        const size_t rhs_a = stage_a_panels * (norb2 + 1);
        const size_t slab_a_est = std::min<size_t>(slab, 1024);
        const size_t first_mult = use_rdm_cache ? 1 : 3;
        const size_t csf_wbytes = (rows * (rhs_a + first_mult * norb2 + stage_a_panels)
                                   + slab_a_est * pairs
                                   + (stage_a_panels + (do_fused_d4 ? 2 : 0)) * (pairs * norb2 / 3)
                                   + (do_fused_d4 ? n6 : 0)) * sizeof(double);
        const size_t csf_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
            opt_cfg, ::bagel::smith_opt::StateMemoryPhase::CIContract, csf_wbytes, 0);
        ::bagel::thread_budget::StateSchedule csf_sched;
        if (can_csf_par && !device_projection) {
          csf_sched = ::bagel::thread_budget::choose_state_schedule(
              nstates, ::bagel::thread_budget::total_threads(),
              csf_wbytes, csf_budget_bytes,
              opt_cfg.state_teams, opt_cfg.state_inner_threads);
        } else {
          csf_sched.outer_teams = 1;
          csf_sched.inner_threads = ::bagel::thread_budget::total_threads();
        }
        const size_t slab_a = std::min<size_t>(slab, csf_sched.outer_teams > 1 ? 1024 : 2048);
        const size_t stage_a_bw = csf_ci::choose_canonical_bw(norb2, stage_a_panels + (do_fused_d4 ? 1 : 0));

        // Let A_m(h) = L(D4_m) sum_n h[n] |C_n>. Linearity gives
        // force_m = hI[m] A_m(hI) and
        // NAC_m = (hJ[m] A_m(hI) + hI[m] A_m(hJ))/2.
        // When a force just used one of the NAC rotations, we need only
        // one broad projection on the other ket. Never divide by a weight,
        // as the cached rotation can have exact zeros. The ordinary
        // per-state NAC expression remains valid for unpaired targets.
        // Only the final action is retained, so its lifetime does not
        // depend on how many E slabs the resident projection requires.
        const bool action_eligible=projection_cache && device_projection && can_cache_v3 &&
            (!row_plan.streamed || action_words) && nstates>=2 && nstates<=64;
        const bool same_action=action_eligible && !is_force &&
            (!row_plan.streamed || (v3_cached && projection_cache->action_v3.lock()==v3_cached &&
                                    projection_cache->action_fock.lock()==fockact_)) &&
            projection_cache->d3.lock()==factored->deci3_rdm &&
            projection_cache->adjoint.size()==rows*nstates;
        const size_t action_bytes=v3_bytes*2 + sizeof(double)*norb2*nstates*((row_plan.streamed ? 0 : rows)+2*pairs);
        // A successful first target already owns the cached action. A
        // replay needs just the same rotated singles as a single NAC
        // column. The Stage A normal-order weights have gone out of
        // scope by Stage B. Bound the additional packed columns by that
        // released space, and use single-column fallback if necessary.
        const bool bounded_replay=!row_plan.streamed && same_action && action_bytes>csf_budget_bytes &&
            do_fused_d4 && add_imag && !opt_cfg.gpu_verify && !cas_response::verify_enabled() &&
            !opt_cfg.state_memory_mb_set && opt_cfg.state_memory_auto &&
            2*norb2*pairs*nstates + 2*rows*nstates <= 4*n6;
        const bool share_action=action_eligible && (action_bytes<=csf_budget_bytes || bounded_replay);
        const bool have_i=share_action && same_action && projection_cache->rotation==factored->h_I;
        const bool have_j=share_action && same_action && projection_cache->rotation==factored->h_J;
        const bool reuse_action=have_i || have_j;

        auto eval_stage_a_state = [&](const int m) {
          const double* d1p = factored->delta_d1[m].data();
          const double* d2p = factored->delta_d2[m].data();
          const double* d3p = factored->delta_d3[m].data();
          const double* d4p = factored->delta_d4[m].data();
          std::vector<double> d1_buf, d2_buf, d3_buf, d4_buf;
          if (add_imag) {
            d1_buf = factored->delta_d1[m];
            d2_buf = factored->delta_d2[m];
            d3_buf = factored->delta_d3[m];
            d4_buf = factored->delta_d4[m];
            const double* const e1 = etensor1_->at(m, m)->data();
            const double* const e2 = etensor2_->at(m, m)->data();
            const double* const e3 = etensor3_->at(m, m)->data();
            const double* const e4 = etensor4_->at(m, m)->data();
            for (size_t i = 0; i < norb2; ++i) d1_buf[i] += e1[i];
            for (size_t i = 0; i < n4; ++i)    d2_buf[i] += e2[i];
            for (size_t i = 0; i < n6; ++i)    d3_buf[i] += e3[i];
            for (size_t i = 0; i < n6; ++i)    d4_buf[i] += e4[i];
            d1p = d1_buf.data();
            d2p = d2_buf.data();
            d3p = d3_buf.data();
            d4p = d4_buf.data();
          }

          bool d4_nz = false;
          for (size_t i = 0; i < n6; ++i) {
            if (d4p[i] != 0.0) {
              d4_nz = true;
              break;
            }
          }

          csf_ci::direct4::CanonicalRdm4Plan d4_plan;
          csf_ci::FusedDirect4State f4s;
          if (do_fused_d4) {
            d4_plan = csf_ci::direct4::build_canonical_rdm4_plan(
                fused_d4_ctx->four_weights->at(static_cast<size_t>(m))->data(), nact, stage_a_bw);
            f4s.plan = &d4_plan;
            f4s.out_p = fused_d4_ctx->actions[static_cast<size_t>(m)]->data();
          }

          const double* const pre_first = use_rdm_cache ? rdm_cache->d_ptr(m) : nullptr;
          const double* const pre_sec = (use_rdm_cache && d4_nz) ? rdm_cache->f_ptr(m) : nullptr;
          double* const dst_m = sum.data() + static_cast<size_t>(m) * rows;
          if (!v3_cached) {
            csf_ci::CanonicalWeights w(nact, 2, /*alloc_three=*/d4_nz, d4_nz ? 0 : -1, stage_a_bw);
            csf_ci::pack_ci_density_canonical_hi_outer(
                w, 0, *fockact_, factored->delta_d0[m], d1p, d2p, d3p, d4_nz ? d4p : nullptr, 1.0);
            csf_ci::pack_ci_density_canonical_hi_outer(
                w, 1, *fockact_, d3_all[m].d0, d3_all[m].d1.data(), d3_all[m].d2.data(), d3_all[m].d3.data(), nullptr, 1.0);
            std::vector<double> out2(rows * 2, 0.0);
            project_ci(c_ptrs[static_cast<size_t>(m)], w, slab_a, 1.0, out2.data(),
                pre_first, pre_sec, do_fused_d4 ? &f4s : nullptr);
            double* const v3_m = v3_built->data() + static_cast<size_t>(m) * rows;
            for (size_t r = 0; r < rows; ++r) {
              dst_m[r] += factor * out2[r];
              v3_m[r] = out2[rows + r];
            }
          } else {
            csf_ci::CanonicalWeights w(nact, 1, /*alloc_three=*/d4_nz, d4_nz ? 0 : -1, stage_a_bw);
            csf_ci::pack_ci_density_canonical_hi_outer(
                w, 0, *fockact_, factored->delta_d0[m], d1p, d2p, d3p, d4_nz ? d4p : nullptr, 1.0);
            project_ci(c_ptrs[static_cast<size_t>(m)], w, slab_a, factor, dst_m,
                pre_first, pre_sec, do_fused_d4 ? &f4s : nullptr);
          }

          if (do_fused_d4) {
            csf_ci::direct4::subtract_rdm4_normal_order(
                d4_plan.w_tilde.data(),
                fused_d4_ctx->rdm2_diag->at(static_cast<size_t>(m))->data(),
                fused_d4_ctx->rdm3_diag->at(static_cast<size_t>(m))->data(),
                static_cast<int>(nact),
                fused_d4_ctx->actions[static_cast<size_t>(m)]->data());
          }

          // For off-diagonal NACME (targetJ != targetI), run Term 3 L(D4_m)|C_tilde_m>
          // right inside the same state-parallel worker (has_three=false, 1 panel, canonical hi-outer).
          if (!is_force && !reuse_action) {
            std::vector<double> coeffs_m(static_cast<size_t>(nstates), 0.0);
            bool any_c = false;
            for (int n = 0; n < nstates; ++n) {
              const double c = factored->c_nm[static_cast<size_t>(n) * nstates + m];
              coeffs_m[static_cast<size_t>(n)] = c;
              if (c != 0.0) any_c = true;
            }
            if (any_c) {
              std::vector<double> c_tilde(rows, 0.0);
              for (int n = 0; n < nstates; ++n) {
                const double c = coeffs_m[static_cast<size_t>(n)];
                if (c == 0.0) continue;
                const double* const pn = c_ptrs[static_cast<size_t>(n)];
                for (size_t r = 0; r < rows; ++r)
                  c_tilde[r] += c * pn[r];
              }
              std::vector<double> first_tilde;
              if (use_rdm_cache && !row_plan.streamed)
                combine_cached_first(*rdm_cache, nstates, coeffs_m.data(), first_tilde);
              const FlatDeci3 d4_m = adjoint_flat_deci3(d3_all[m], nact);
              csf_ci::CanonicalWeights w_d4(nact, 1, /*alloc_three=*/false);
              csf_ci::pack_ci_density_canonical_hi_outer(
                  w_d4, 0, *fockact_, d4_m.d0, d4_m.d1.data(), d4_m.d2.data(), d4_m.d3.data(), nullptr, 1.0);
              project_ci(c_tilde.data(), w_d4, slab_a, factor, dst_m,
                  first_tilde.empty() ? nullptr : first_tilde.data(), nullptr, nullptr);
            }
          }
        };

        if (csf_sched.outer_teams > 1) {
          ::bagel::thread_budget::ScopedNestedBudget nested(csf_sched.outer_teams, csf_sched.inner_threads);
          ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
          #pragma omp parallel num_threads(csf_sched.outer_teams) proc_bind(spread)
#endif
          {
            ::bagel::thread_budget::ScopedWorkerBudget wb(csf_sched.inner_threads);
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int m = 0; m < nstates; ++m) {
              if (exc.has_exception()) continue;
              exc.run([&]() { eval_stage_a_state(m); });
            }
          }
          exc.rethrow_if_any();
        } else {
          for (int m = 0; m < nstates; ++m)
            eval_stage_a_state(m);
        }

        if (do_fused_d4) {
          fused_d4_ctx->executed = true;
          if (native) {
            for (int m = 0; m < nstates; ++m)
              std::printf("NATIVE_CSF_RDM4_VJP state=%d rows=%zu\n", m, rows);
          }
        }

        if (!v3_cached && can_cache_v3)
          V3CSFCache::instance().store(info_, v2_, h1_, f1_, t2all_, ci, table, nstates, nact, rows, v3_built);

        // Term 2: sum[m] += factor * sum_n c_nm * v3[n]
        const double* const v3_ptr = v3_cached ? v3_cached->data() : v3_built->data();
        const int nth_t2 = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nth_t2) proc_bind(close) if (nth_t2 > 1 && rows * static_cast<size_t>(nstates) >= 16384)
#endif
        for (int m = 0; m < nstates; ++m) {
          double* const dst = sum.data() + static_cast<size_t>(m) * rows;
          for (int n = 0; n < nstates; ++n) {
            const double w_nm = factor * factored->c_nm[static_cast<size_t>(n) * nstates + m];
            if (w_nm == 0.0) continue;
            const double* const src = v3_ptr + static_cast<size_t>(n) * rows;
            for (size_t r = 0; r < rows; ++r)
              dst[r] += w_nm * src[r];
          }
        }

        // Stage B. The complementary NAC action has exactly the same
        // column layout as the force action, with a different rotated ket.
        if (is_force || reuse_action) {
          const auto& rotation=have_i ? factored->h_J : factored->h_I;
          std::vector<int> active_m;
          active_m.reserve(nstates);
          for (int m = 0; m < nstates; ++m)
            // Keep zero rotation columns in the streamed case, so the
            // projection can accumulate into sum without a second CI matrix.
            if (share_action || row_plan.streamed || rotation[m] != 0.0)
              active_m.push_back(m);
          if (!active_m.empty()) {
            std::vector<double> c_I(rows, 0.0);
            for (int n = 0; n < nstates; ++n) {
              const double hn = rotation[n];
              if (hn == 0.0) continue;
              const double* const pn = c_ptrs[static_cast<size_t>(n)];
              for (size_t r = 0; r < rows; ++r)
                c_I[r] += hn * pn[r];
            }
            std::vector<double> first_I;
            if (use_rdm_cache && !row_plan.streamed)
              combine_cached_first(*rdm_cache, nstates, rotation.data(), first_I);
            const size_t n_active = active_m.size();
            csf_ci::CanonicalWeights w_d4(nact, n_active, /*alloc_three=*/false);
            const int nth_pack = ::bagel::thread_budget::worker_threads();
            ::bagel::thread_budget::ParallelExceptionSlot exc_pack;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth_pack) proc_bind(close) if (nth_pack > 1 && n_active > 1)
#endif
            for (size_t idx = 0; idx < n_active; ++idx) {
              if (exc_pack.has_exception()) continue;
              exc_pack.run([&]() {
                const int m = active_m[idx];
                const FlatDeci3 d4_m = adjoint_flat_deci3(d3_all[m], nact);
                csf_ci::pack_ci_density_canonical_hi_outer(
                    w_d4, idx, *fockact_, d4_m.d0,
                    d4_m.d1.data(), d4_m.d2.data(), d4_m.d3.data(), nullptr, share_action ? 1.0 : rotation[m]);
              });
            }
            exc_pack.rethrow_if_any();
            const size_t slab_b = std::min<size_t>(slab, 2048);
            if (share_action) {
              std::vector<double> action(rows*n_active,0.);
              if (bounded_replay) {
                const bool projected=project_ci(c_I.data(),w_d4,slab_b,1.,action.data(),
                                                first_I.data(),nullptr,nullptr,true);
                if (!projected) {
                  // A wide host replay would allocate nstates product
                  // panels. Retry one column at a time instead.
                  for (int m=0; m<nstates; ++m) {
                    const FlatDeci3 d4_m=adjoint_flat_deci3(d3_all[m],nact);
                    csf_ci::CanonicalWeights one(nact,1,false);
                    csf_ci::pack_ci_density_canonical_hi_outer(one,0,*fockact_,d4_m.d0,
                        d4_m.d1.data(),d4_m.d2.data(),d4_m.d3.data(),nullptr,1.);
                    project_ci(c_I.data(),one,slab_b,1.,action.data()+size_t(m)*rows,
                               first_I.data(),nullptr,nullptr);
                  }
                }
              } else {
                project_ci(c_I.data(), w_d4, slab_b, 1., action.data(),
                           first_I.empty() ? nullptr : first_I.data(), nullptr, nullptr);
              }
              auto& saved=*projection_cache;
              for (int m=0; m<nstates; ++m) {
                const size_t start=size_t(m)*rows;
                if (is_force) {
                  for (size_t r=0; r<rows; ++r)
                    sum[start+r]+=factor*rotation[m]*action[start+r];
                } else {
                  for (size_t r=0; r<rows; ++r)
                    sum[start+r]+=0.5*factor*(rotation[m]*saved.adjoint[start+r]+saved.rotation[m]*action[start+r]);
                }
              }
              if (is_force) {
                saved.d3=factored->deci3_rdm;
                saved.action_v3=v3_cached ? v3_cached : v3_built;
                saved.action_fock=fockact_;
                saved.rotation=rotation;
                saved.adjoint.swap(action);
              }
              std::printf("CAS_RESPONSE_CI_ACTION rows=%zu states=%d stored=%d reused=%d bounded=%d\n",
                          rows,nstates,int(is_force),int(reuse_action),int(bounded_replay));
            } else if (n_active == static_cast<size_t>(nstates)) {
              project_ci(c_I.data(), w_d4, slab_b, factor, sum.data(),
                  first_I.empty() ? nullptr : first_I.data(), nullptr, nullptr);
            } else {
              std::vector<double> tmp(rows * n_active, 0.0);
              project_ci(c_I.data(), w_d4, slab_b, factor, tmp.data(),
                  first_I.empty() ? nullptr : first_I.data(), nullptr, nullptr);
              for (size_t idx = 0; idx < n_active; ++idx) {
                double* const dst = sum.data() + static_cast<size_t>(active_m[idx]) * rows;
                const double* const src = tmp.data() + idx * rows;
                for (size_t r = 0; r < rows; ++r)
                  dst[r] += src[r];
              }
            }
          }
        }
      } else {
        std::fprintf(stdout,"CI CSF gradient: det=%zu csf=%zu states=%d slab=%zu projection_max=%.12e check=%d canonical=1 rdm_cache=%s\n",
                     ndet,rows,nstates,slab,max_residual,csf_mode=="check",use_rdm_cache ? "hit" : "miss");
        const size_t rhs = static_cast<size_t>(nstates) * (norb2 + 1);
        const size_t slab_par = std::min<size_t>(slab, 2048);
        const size_t csf_wbytes = (rows * (rhs + (use_rdm_cache ? 1 : 3) * norb2 + static_cast<size_t>(nstates))
                                   + slab_par * pairs + 2 * (pairs * norb2 / 3) * static_cast<size_t>(nstates)) * sizeof(double);
        const size_t csf_extra_reserved = static_cast<size_t>(nstates) * rows * static_cast<size_t>(nstates) * sizeof(double);
        const size_t csf_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
            opt_cfg, ::bagel::smith_opt::StateMemoryPhase::CIContract, csf_wbytes, csf_extra_reserved);
        ::bagel::thread_budget::StateSchedule csf_sched;
        if (can_csf_par) {
          csf_sched = ::bagel::thread_budget::choose_state_schedule(
              nstates, ::bagel::thread_budget::total_threads(),
              csf_wbytes, csf_budget_bytes,
              opt_cfg.state_teams, opt_cfg.state_inner_threads);
        } else {
          csf_sched.outer_teams = 1;
          csf_sched.inner_threads = ::bagel::thread_budget::total_threads();
        }
        if (csf_sched.outer_teams > 1) {
          ensure_denci();
          std::vector<std::vector<double>> loc_sums(nstates);
          ::bagel::thread_budget::ScopedNestedBudget nested(csf_sched.outer_teams, csf_sched.inner_threads);
          ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
          #pragma omp parallel num_threads(csf_sched.outer_teams) proc_bind(spread)
#endif
          {
            ::bagel::thread_budget::ScopedWorkerBudget wb(csf_sched.inner_threads);
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int s = 0; s < nstates; ++s) {
              if (exc.has_exception()) continue;
              exc.run([&]() {
                auto weights = make_canonical_weights(s);
                loc_sums[s].assign(rows * nstates, 0.0);
                contract(c_ptrs[static_cast<size_t>(s)], *weights, slab_par, factor,
                    loc_sums[s].data(),
                    use_rdm_cache ? rdm_cache->d_ptr(s) : nullptr,
                    use_rdm_cache ? rdm_cache->f_ptr(s) : nullptr,
                    nullptr);
              });
            }
          }
          exc.rethrow_if_any();
          const size_t total_out = rows * static_cast<size_t>(nstates);
          const int nth_red = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth_red) proc_bind(close) if (nth_red > 1 && total_out >= 16384)
#endif
          for (size_t idx = 0; idx < total_out; ++idx) {
            double acc = 0.0;
            for (int s = 0; s < nstates; ++s) acc += loc_sums[s][idx];
            sum[idx] = acc;
          }
        } else {
          for (int s=0; s<nstates; ++s) {
            auto weights = make_canonical_weights(s);
            contract(c_ptrs[static_cast<size_t>(s)], *weights, slab_par, factor,
                sum.data(),
                use_rdm_cache ? rdm_cache->d_ptr(s) : nullptr,
                use_rdm_cache ? rdm_cache->f_ptr(s) : nullptr,
                nullptr);
          }
        }
      }
      if (native) {
        native->source=make_shared<Matrix>(rows,nstates,true);
        copy(sum.begin(),sum.end(),native->source->data());
        native->table=table;
        printf("CSF_PT2_SOURCE rows=%zu roots=%d\n",rows,nstates);
        return;
      }
      auto target=csf_mode=="check" ? std::make_shared<Dvec>(det,nstates) : ci_deriv_;
      for (int s=0; s<nstates; ++s) table->expand(sum.data()+rows*s,target->data(s)->data());
      if (csf_mode!="check") return;
      csf_check=std::move(target);
    }
  }
  ensure_denci();
  cout << "    * CI Fock correction: " << (fold_fock ? "folded weights" : "determinant columns") << endl;
  CIProjectionCache* cache = nullptr;
  if (projection_cache && mode == "packed" && npass == 1 && mpi__->size() == 1 &&
      projection_cache->prepare(info_->ref()->civectors(), fockact_, fold_fock, ndet, norb2, nstates, ijmax))
    cache = projection_cache;
  for (int nst = 0; nst != nstates; ++nst) {
    if (npass > 1)
      cout << "       - CI derivative contraction (state " << setw(2) << nst + 1 << ") will be done with " << npass << " passes" << endl;

    std::shared_ptr<Dvec> d1;
    std::unique_ptr<PackedCIDensities> weights;
    int diag_state = -1;
    if (mode == "packed") {
      // Dvec stores the complete CI columns consecutively, including across passes.
      d1 = info_->ref()->rdm1deriv(nst);
      rdm2fderiv_ = ci_deriv::fock_projection(*d1, *fockact_);
      weights = make_weights(nst, fold_fock, diag_state);
    } else {
      rdm2fderiv_ = SpinFreeMethod<double>::feed_rdm_2fderiv(info_, fockact_, nst);
    }

    if (npass > 1)
      timer.tick_print("Fock-weighted 2RDM derivative");

    // embarrasingly parallel mode. npass > 1 -> distribute among the nodes.
    // otherwise just do using all the nodes.
    const int nproc = npass > 1 ? 1 : mpi__->size();
    const int ncomm = mpi__->size() / nproc;
    const int icomm = mpi__->rank() / nproc;
    mpi__->split(ncomm);

    for (size_t ipass = 0; ipass != npass; ++ipass) {
      if (ipass % ncomm == icomm && ncomm != icomm) {
        const size_t ioffset = ipass * nsize;
        if (ioffset >= ndet) continue;
        const size_t isize = std::min(nsize, ndet-ioffset);
        if (weights) {
          contract_ci_chunk(ioffset, isize, factor, *info_->ref()->civectors()->data(nst),
                            *d1, *rdm2fderiv_, *fockact_, *weights, *ci_deriv_, fold_fock, diag_state, cache, nst);
        } else {
          tie(rdm0deriv_, rdm1deriv_, rdm2deriv_, rdm3fderiv_)
            = SpinFreeMethod<double>::feed_rdm_deriv(info_, fockact_, nst, ioffset, isize, rdm2fderiv_);
          for (int mst = 0; mst != nstates; ++mst) {
            den0cirdmt = den0cirdm->at(nst, mst);
            den1cirdmt = den1cirdm->at(nst, mst);
            den2cirdmt = den2cirdm->at(nst, mst);
            den3cirdmt = den3cirdm->at(nst, mst);
            den4cirdmt = den4cirdm->at(nst, mst);

            shared_ptr<VectorB> bdata = contract_rdm_deriv(info_->ciwfn(), ioffset, isize, fockact_);
            blas::ax_plus_y_n(factor, bdata->data(), ndet, ci_deriv_->data(mst)->data());
          }
        }

        if (npass > 1) {
          stringstream ss; ss << "Multipassing (" << setw(2) << ipass + 1 << " / " << npass << ")";
          timer.tick_print(ss.str());
        }
      }
    }
    mpi__->merge();
  }

  if (npass > 1)
    for (int mst = 0; mst != nstates; ++mst)
      mpi__->allreduce(ci_deriv_->data(mst)->data(), ndet);
  if (csf_check) {
    double max_abs=0, max_scaled=0;
    for (int s=0; s<nstates; ++s) {
      double dn=0, norm=0;
      for (size_t r=0; r<ndet; ++r) {
        const double d=ci_deriv_->data(s)->data()[r], c=csf_check->data(s)->data()[r];
        if (!std::isfinite(d) || !std::isfinite(c)) throw std::runtime_error("nonfinite CI derivative");
        const double error=c-d;
        dn+=error*error;
        norm+=d*d;
        max_abs=std::max(max_abs,std::abs(error));
      }
      max_scaled=std::max(max_scaled,std::sqrt(dn)/std::max(1.0,std::sqrt(norm)));
    }
    std::fprintf(stdout,"CI CSF gradient check: max_abs=%.12e max_scaled_norm=%.12e\n",max_abs,max_scaled);
    if (!(max_scaled<=2.0e-8)) throw std::runtime_error("CSF CI derivative differs from determinant reference");
  }

}


tuple<shared_ptr<Vec<double>>,shared_ptr<VecRDM<1>>,shared_ptr<VecRDM<2>>,shared_ptr<VecRDM<3>>,shared_ptr<VecRDM<3>>> MSCASPT2::MSCASPT2::feed_denci() {
  const int nstates = info_->ciwfn()->nstates();
  const size_t nact  = info_->nact();

  auto den0cirdm = make_shared<Vec<double>>();
  auto den1cirdm = make_shared<VecRDM<1>>();
  auto den2cirdm = make_shared<VecRDM<2>>();
  auto den3cirdm = make_shared<VecRDM<3>>();
  auto den4cirdm = make_shared<VecRDM<3>>();

  if (auto factored = ::bagel::SMITH::MSCASPT2::detail::get_factored_sssr_deci(this)) {
    if (factored->deci3_rdm && factored->nstates == nstates && factored->nact == nact) {
      const int npairs = nstates * nstates;
      const bool add_imag = info_->shift_imag() && info_->shift() != 0.0;
      const size_t p = nact * nact;
      const size_t n4 = p * p;
      const size_t n6 = n4 * p;
      std::vector<size_t> swap1(p);
      for (size_t q = 0; q < nact; ++q)
        for (size_t r = 0; r < nact; ++r)
          swap1[r + nact * q] = q + nact * r;

      vector<shared_ptr<double>> d0_out(npairs);
      vector<shared_ptr<RDM<1>>> d1_out(npairs);
      vector<shared_ptr<RDM<2>>> d2_out(npairs);
      vector<shared_ptr<RDM<3>>> d3_out(npairs), d4_out(npairs);

      const auto& d3_all = *factored->deci3_rdm;
      const int nth = ::bagel::thread_budget::worker_threads();
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) proc_bind(close) if (nth > 1 && npairs > 1)
#endif
      for (int idx = 0; idx < npairs; ++idx) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const int nst = idx / nstates;
          const int mst = idx % nstates;
          const double c = factored->c_nm[static_cast<size_t>(nst) * nstates + mst];
          const auto& dn = d3_all[nst];
          const auto& dm = d3_all[mst];

          const double d0v = (nst == mst ? factored->delta_d0[mst] : 0.0) + c * (dn.d0 + dm.d0);
          d0_out[idx] = make_shared<double>(d0v);

          auto d1 = make_shared<RDM<1>>(nact);
          auto d2 = make_shared<RDM<2>>(nact);
          auto d3 = make_shared<RDM<3>>(nact);
          auto d4 = make_shared<RDM<3>>(nact);

          double* const p1 = d1->data();
          double* const p2 = d2->data();
          double* const p3 = d3->data();
          double* const p4 = d4->data();

          if (nst == mst) {
            std::copy_n(factored->delta_d1[mst].data(), p, p1);
            std::copy_n(factored->delta_d2[mst].data(), n4, p2);
            std::copy_n(factored->delta_d3[mst].data(), n6, p3);
            std::copy_n(factored->delta_d4[mst].data(), n6, p4);
          }
          if (c != 0.0) {
            for (size_t a = 0; a < p; ++a)
              p1[a] += c * (dn.d1[a] + dm.d1[swap1[a]]);
            for (size_t b = 0; b < p; ++b) {
              const size_t sb = swap1[b];
              const double* const s1 = dn.d2.data() + p * b;
              const double* const s2 = dm.d2.data() + p * sb;
              double* const dst = p2 + p * b;
              for (size_t a = 0; a < p; ++a)
                dst[a] += c * (s1[a] + s2[swap1[a]]);
            }
            for (size_t c3 = 0; c3 < p; ++c3) {
              const size_t sc3 = swap1[c3];
              for (size_t b3 = 0; b3 < p; ++b3) {
                const size_t sb3 = swap1[b3];
                const double* const s1 = dn.d3.data() + p * (b3 + p * c3);
                const double* const s2 = dm.d3.data() + p * (sb3 + p * sc3);
                double* const dst = p3 + p * (b3 + p * c3);
                for (size_t a3 = 0; a3 < p; ++a3)
                  dst[a3] += c * (s1[a3] + s2[swap1[a3]]);
              }
            }
          }
          if (add_imag && nst == mst) {
            *d1 += *etensor1_->at(mst, mst);
            *d2 += *etensor2_->at(mst, mst);
            *d3 += *etensor3_->at(mst, mst);
            *d4 += *etensor4_->at(mst, mst);
          }
          d1_out[idx] = std::move(d1);
          d2_out[idx] = std::move(d2);
          d3_out[idx] = std::move(d3);
          d4_out[idx] = std::move(d4);
        });
      }
      exc.rethrow_if_any();

      for (int nst = 0; nst < nstates; ++nst) {
        for (int mst = 0; mst < nstates; ++mst) {
          const int idx = nst * nstates + mst;
          den0cirdm->emplace(nst, mst, std::move(d0_out[idx]));
          den1cirdm->emplace(nst, mst, std::move(d1_out[idx]));
          den2cirdm->emplace(nst, mst, std::move(d2_out[idx]));
          den3cirdm->emplace(nst, mst, std::move(d3_out[idx]));
          den4cirdm->emplace(nst, mst, std::move(d4_out[idx]));
        }
      }
      return tie(den0cirdm, den1cirdm, den2cirdm, den3cirdm, den4cirdm);
    }
  }

  const bool all_local = (mpi__ && mpi__->size() == 1) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(den0ciall) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(den1ciall) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(den2ciall) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(den3ciall) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(den4ciall);

  if (all_local) {
    const int npairs = nstates * nstates;
    const bool add_imag = info_->shift_imag() && info_->shift() != 0.0;
    vector<const Tensor*> t0_v(npairs), t1_v(npairs), t2_v(npairs), t3_v(npairs), t4_v(npairs);
    vector<const RDM<1>*> e1_v(npairs, nullptr);
    vector<const RDM<2>*> e2_v(npairs, nullptr);
    vector<const RDM<3>*> e3_v(npairs, nullptr), e4_v(npairs, nullptr);
    for (int nst = 0; nst < nstates; ++nst) {
      for (int mst = 0; mst < nstates; ++mst) {
        const int idx = nst * nstates + mst;
        t0_v[idx] = den0ciall->at(nst, mst).get();
        t1_v[idx] = den1ciall->at(nst, mst).get();
        t2_v[idx] = den2ciall->at(nst, mst).get();
        t3_v[idx] = den3ciall->at(nst, mst).get();
        t4_v[idx] = den4ciall->at(nst, mst).get();
        if (add_imag && (!info_->sssr() || nst == mst)) {
          e1_v[idx] = etensor1_->at(nst, mst).get();
          e2_v[idx] = etensor2_->at(nst, mst).get();
          e3_v[idx] = etensor3_->at(nst, mst).get();
          e4_v[idx] = etensor4_->at(nst, mst).get();
        }
      }
    }

    vector<shared_ptr<double>> d0_out(npairs);
    vector<shared_ptr<RDM<1>>> d1_out(npairs);
    vector<shared_ptr<RDM<2>>> d2_out(npairs);
    vector<shared_ptr<RDM<3>>> d3_out(npairs), d4_out(npairs);

    const size_t nact2 = nact * nact;
    const size_t nact4 = nact2 * nact2;
    const size_t nact6 = nact4 * nact2;
    const int nth = ::bagel::thread_budget::worker_threads();
    ::bagel::thread_budget::ParallelExceptionSlot exc;

    auto copy_rank2 = [&](const Tensor& src, RDM<1>& dst) {
      const vector<IndexRange> o = src.indexrange();
      const double* const base = src.storage_window().local_data();
      if (o[0].nblock() == 1 && o[1].nblock() == 1 &&
          o[0].front().size() == nact && o[1].front().size() == nact &&
          src.storage_window().localsize() == nact2) {
        std::copy_n(base, nact2, dst.data());
        return;
      }
      const int off0 = o[0].front().offset(), off1 = o[1].front().offset();
      for (auto& i1 : o[1].range())
        for (auto& i0 : o[0].range()) {
          const double* const blk = base + std::get<1>(src.storage_window().locate(generate_hash_key(i0, i1)));
          for (size_t io1 = 0; io1 < i1.size(); ++io1)
            std::copy_n(blk + i0.size() * io1, i0.size(), dst.element_ptr(i0.offset() - off0, io1 + i1.offset() - off1));
        }
    };

    auto copy_rank4 = [&](const Tensor& src, RDM<2>& dst) {
      const vector<IndexRange> o = src.indexrange();
      const double* const base = src.storage_window().local_data();
      if (o[0].nblock() == 1 && o[1].nblock() == 1 && o[2].nblock() == 1 && o[3].nblock() == 1 &&
          o[0].front().size() == nact && o[1].front().size() == nact &&
          o[2].front().size() == nact && o[3].front().size() == nact &&
          src.storage_window().localsize() == nact4) {
        std::copy_n(base, nact4, dst.data());
        return;
      }
      const int off0 = o[0].front().offset(), off1 = o[1].front().offset();
      const int off2 = o[2].front().offset(), off3 = o[3].front().offset();
      for (auto& i3 : o[3].range())
        for (auto& i2 : o[2].range())
          for (auto& i1 : o[1].range())
            for (auto& i0 : o[0].range()) {
              const double* const blk = base + std::get<1>(src.storage_window().locate(generate_hash_key(i0, i1, i2, i3)));
              for (size_t io3 = 0; io3 < i3.size(); ++io3)
                for (size_t io2 = 0; io2 < i2.size(); ++io2)
                  for (size_t io1 = 0; io1 < i1.size(); ++io1)
                    std::copy_n(blk + i0.size() * (io1 + i1.size() * (io2 + i2.size() * io3)), i0.size(),
                                dst.element_ptr(i0.offset() - off0, io1 + i1.offset() - off1,
                                                io2 + i2.offset() - off2, io3 + i3.offset() - off3));
            }
    };

    auto copy_rank6 = [&](const Tensor& src, RDM<3>& dst) {
      const vector<IndexRange> o = src.indexrange();
      const double* const base = src.storage_window().local_data();
      if (o[0].nblock() == 1 && o[1].nblock() == 1 && o[2].nblock() == 1 &&
          o[3].nblock() == 1 && o[4].nblock() == 1 && o[5].nblock() == 1 &&
          o[0].front().size() == nact && o[1].front().size() == nact &&
          o[2].front().size() == nact && o[3].front().size() == nact &&
          o[4].front().size() == nact && o[5].front().size() == nact &&
          src.storage_window().localsize() == nact6) {
        std::copy_n(base, nact6, dst.data());
        return;
      }
      const int off0 = o[0].front().offset(), off1 = o[1].front().offset(), off2 = o[2].front().offset();
      const int off3 = o[3].front().offset(), off4 = o[4].front().offset(), off5 = o[5].front().offset();
      for (auto& i5 : o[5].range())
        for (auto& i4 : o[4].range())
          for (auto& i3 : o[3].range())
            for (auto& i2 : o[2].range())
              for (auto& i1 : o[1].range())
                for (auto& i0 : o[0].range()) {
                  const double* const blk = base + std::get<1>(src.storage_window().locate(generate_hash_key(i0, i1, i2, i3, i4, i5)));
                  for (size_t io5 = 0; io5 < i5.size(); ++io5)
                    for (size_t io4 = 0; io4 < i4.size(); ++io4)
                      for (size_t io3 = 0; io3 < i3.size(); ++io3)
                        for (size_t io2 = 0; io2 < i2.size(); ++io2)
                          for (size_t io1 = 0; io1 < i1.size(); ++io1)
                            std::copy_n(blk + i0.size() * (io1 + i1.size() * (io2 + i2.size() * (io3 + i3.size() * (io4 + i4.size() * io5)))),
                                        i0.size(), dst.element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2,
                                                                   io3 + i3.offset() - off3, io4 + i4.offset() - off4, io5 + i5.offset() - off5));
                }
    };

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) proc_bind(close) if (nth > 1 && npairs > 1)
#endif
    for (int idx = 0; idx < npairs; ++idx) {
      if (exc.has_exception()) continue;
      exc.run([&]() {
        d0_out[idx] = make_shared<double>(t0_v[idx]->storage_window().local_data()[0]);
        auto d1 = make_shared<RDM<1>>(nact);
        copy_rank2(*t1_v[idx], *d1);
        auto d2 = make_shared<RDM<2>>(nact);
        copy_rank4(*t2_v[idx], *d2);
        auto d3 = make_shared<RDM<3>>(nact);
        copy_rank6(*t3_v[idx], *d3);
        auto d4 = make_shared<RDM<3>>(nact);
        copy_rank6(*t4_v[idx], *d4);
        if (e1_v[idx]) {
          *d1 += *e1_v[idx];
          *d2 += *e2_v[idx];
          *d3 += *e3_v[idx];
          *d4 += *e4_v[idx];
        }
        d1_out[idx] = std::move(d1);
        d2_out[idx] = std::move(d2);
        d3_out[idx] = std::move(d3);
        d4_out[idx] = std::move(d4);
      });
    }
    exc.rethrow_if_any();

    for (int nst = 0; nst < nstates; ++nst) {
      for (int mst = 0; mst < nstates; ++mst) {
        const int idx = nst * nstates + mst;
        den0cirdm->emplace(nst, mst, std::move(d0_out[idx]));
        den1cirdm->emplace(nst, mst, std::move(d1_out[idx]));
        den2cirdm->emplace(nst, mst, std::move(d2_out[idx]));
        den3cirdm->emplace(nst, mst, std::move(d3_out[idx]));
        den4cirdm->emplace(nst, mst, std::move(d4_out[idx]));
      }
    }
    return tie(den0cirdm, den1cirdm, den2cirdm, den3cirdm, den4cirdm);
  }

  for (int nst = 0; nst != nstates; ++nst) {
    for (int mst = 0; mst != nstates; ++mst) {
        den0cit = den0ciall->at(nst, mst);
        den1cit = den1ciall->at(nst, mst);
        den2cit = den2ciall->at(nst, mst);
        den3cit = den3ciall->at(nst, mst);
        den4cit = den4ciall->at(nst, mst);
        mpi__->barrier();

        // collect den0ci
        {
          unique_ptr<double[]> d0data = den0cit->get_block();
          auto d0 = make_shared<double>(d0data[0]);
          den0cirdm->emplace(nst, mst, d0);
        }

        // collect den1ci
        {
          vector<IndexRange> o = den1cit->indexrange();
          const int off0 = o[0].front().offset();
          const int off1 = o[1].front().offset();
          auto d1 = make_shared<RDM<1>>(nact);
          for (auto& i1 : o[1].range())
            for (auto& i0 : o[0].range()) {
              auto input = den1cit->get_block(i0, i1);
              for (size_t io1 = 0; io1 != i1.size(); ++io1)
                copy_n(&input[0 + i0.size() * io1], i0.size(), d1->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1));
            }
          den1cirdm->emplace(nst, mst, d1);
        }

        // collect den2ci
        {
          vector<IndexRange>o = den2cit->indexrange();
          const int off0 = o[0].front().offset();
          const int off1 = o[1].front().offset();
          const int off2 = o[2].front().offset();
          const int off3 = o[3].front().offset();
          auto d2 = make_shared<RDM<2>>(nact);
          for (auto& i3 : o[3].range())
            for (auto& i2 : o[2].range())
              for (auto& i1 : o[1].range())
                for (auto& i0 : o[0].range()) {
                  auto input = den2cit->get_block(i0, i1, i2, i3);
                  for (size_t io3 = 0; io3 != i3.size(); ++io3)
                    for (size_t io2 = 0; io2 != i2.size(); ++io2)
                      for (size_t io1 = 0; io1 != i1.size(); ++io1)
                        copy_n(&input[0 + i0.size() * (io1 + i1.size() * (io2 + i2.size() * io3))], i0.size(),
                               d2->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2, io3 + i3.offset() - off3));
                }
          den2cirdm->emplace(nst, mst, d2);
        }

        // collect den3ci
        {
          vector<IndexRange>o = den3cit->indexrange();
          const int off0 = o[0].front().offset();
          const int off1 = o[1].front().offset();
          const int off2 = o[2].front().offset();
          const int off3 = o[3].front().offset();
          const int off4 = o[4].front().offset();
          const int off5 = o[5].front().offset();
          auto d3 = make_shared<RDM<3>>(nact);
          for (auto& i5 : o[5].range())
            for (auto& i4 : o[4].range())
              for (auto& i3 : o[3].range())
                for (auto& i2 : o[2].range())
                  for (auto& i1 : o[1].range())
                    for (auto& i0 : o[0].range()) {
                      auto input = den3cit->get_block(i0, i1, i2, i3, i4, i5);
                      for (size_t io5 = 0; io5 != i5.size(); ++io5)
                        for (size_t io4 = 0; io4 != i4.size(); ++io4)
                          for (size_t io3 = 0; io3 != i3.size(); ++io3)
                            for (size_t io2 = 0; io2 != i2.size(); ++io2)
                              for (size_t io1 = 0; io1 != i1.size(); ++io1)
                                copy_n(&input[0 + i0.size() * (io1 + i1.size() * (io2 + i2.size() * (io3 + i3.size() * (io4 + i4.size() * io5))))],
                                       i0.size(), d3->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2,
                                       io3 + i3.offset() - off3, io4 + i4.offset() - off4, io5 + i5.offset() - off5));
                    }
          den3cirdm->emplace(nst, mst, d3);
        }

        // collect den4ci
        {
          vector<IndexRange>o = den4cit->indexrange();
          const int off0 = o[0].front().offset();
          const int off1 = o[1].front().offset();
          const int off2 = o[2].front().offset();
          const int off3 = o[3].front().offset();
          const int off4 = o[4].front().offset();
          const int off5 = o[5].front().offset();
          auto d4 = make_shared<RDM<3>>(nact);
          for (auto& i5 : o[5].range())
            for (auto& i4 : o[4].range())
              for (auto& i3 : o[3].range())
                for (auto& i2 : o[2].range())
                  for (auto& i1 : o[1].range())
                    for (auto& i0 : o[0].range()) {
                      auto input = den4cit->get_block(i0, i1, i2, i3, i4, i5);
                      for (size_t io5 = 0; io5 != i5.size(); ++io5)
                        for (size_t io4 = 0; io4 != i4.size(); ++io4)
                          for (size_t io3 = 0; io3 != i3.size(); ++io3)
                            for (size_t io2 = 0; io2 != i2.size(); ++io2)
                              for (size_t io1 = 0; io1 != i1.size(); ++io1)
                                copy_n(&input[0 + i0.size() * (io1 + i1.size() * (io2 + i2.size() * (io3 + i3.size() * (io4 + i4.size() * io5))))],
                                       i0.size(), d4->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2,
                                       io3 + i3.offset() - off3, io4 + i4.offset() - off4, io5 + i5.offset() - off5));
                    }
          den4cirdm->emplace(nst, mst, d4);
        }
        // All determinant batches contract the same density for this reference pair.
        if (info_->shift_imag() && info_->shift() != 0.0 && (!info_->sssr() || nst == mst)) {
          *den1cirdm->at(nst, mst) += *etensor1_->at(nst, mst);
          *den2cirdm->at(nst, mst) += *etensor2_->at(nst, mst);
          *den3cirdm->at(nst, mst) += *etensor3_->at(nst, mst);
          *den4cirdm->at(nst, mst) += *etensor4_->at(nst, mst);
        }
    }
  }

  return tie(den0cirdm, den1cirdm, den2cirdm, den3cirdm, den4cirdm);
}


shared_ptr<VectorB> MSCASPT2::MSCASPT2::contract_rdm_deriv(shared_ptr<const CIWfn> ciwfn, int offset, int size, shared_ptr<const Matrix> fock) {
  const size_t ndet = ci_deriv_->data(0)->size();
  const size_t nact  = info_->nact();
  auto out = make_shared<VectorB>(ndet);

  // rdm0deriv contraction
  {
    blas::ax_plus_y_n(*den0cirdmt, rdm0deriv_->data(), size, out->data()+offset);
  }

  // rdm1deriv contraction
  {
    const size_t nact2 = nact * nact;
    dgemv_("N", size, nact2, 1.0, rdm1deriv_->data(), size, den1cirdmt->data(), 1, 1.0, out->data()+offset, 1);
  }

  // rdm2deriv contraction
  {
    const size_t nact2 = nact * nact;
    const size_t nact4 = nact2 * nact2;
    dgemv_("N", size, nact4, 1.0, rdm2deriv_->data(), size, den2cirdmt->data(), 1, 1.0, out->data()+offset, 1);
  }

  // rdm3, 4 deriv contraction
  {
    const size_t nact2 = nact * nact;
    const size_t nact4 = nact2 * nact2;
    const size_t nact5 = nact4 * nact;
    shared_ptr<RDM<3>> den3cif = den4cirdmt->clone();
    cas_response::gemm("N", "T", nact5, nact, nact, -1.0, den4cirdmt->data(), nact5, fock->data(), nact, 1.0, den3cif->data(), nact5, "ci");

    const size_t nact6 = nact4 * nact2;
    blas::ax_plus_y_n(1.0, den3cirdmt->data(), nact6, den3cif->data());

    {
      shared_ptr<RDM<2>> den3cis = den2cirdmt->clone();
      for (int i = 0; i != nact; ++i)
        for (int j = 0; j != nact; ++j)
          for (int l = 0; l != nact; ++l)
            for (int m = 0; m != nact; ++m)
              for (int n = 0; n != nact; ++n) {
                den3cis->element(i,l,m,n) += den3cif->element(i,j,j,l,m,n);
                den3cis->element(i,l,m,n) += den3cif->element(m,j,i,l,j,n);
              }
      dgemv_("N", size, nact4, -1.0, rdm2deriv_->data(), size, den3cis->data(), 1, 1.0, out->data()+offset, 1);
    }

    {
      shared_ptr<RDM<2>> den3cis = den2cirdmt->clone();
      for (int i = 0; i != nact; ++i)
        for (int j = 0; j != nact; ++j)
          for (int l = 0; l != nact; ++l)
            for (int m = 0; m != nact; ++m)
              for (int n = 0; n != nact; ++n) {
                den3cis->element(i,l,m,n) += den4cirdmt->element(j,n,i,l,m,j);
                den3cis->element(i,l,m,n) += den4cirdmt->element(i,l,j,n,m,j);
              }
      dgemv_("N", size, nact4, -1.0, rdm3fderiv_->data(), size, den3cis->data(), 1, 1.0, out->data()+offset, 1);
    }

    {
      shared_ptr<Matrix> dtensor = rdm1deriv_->clone();
      // TODO these operations should be made half (nact4 -> nunique)
      cas_response::gemm("N", "T", size, nact2, nact4, 1.0, rdm2deriv_->data(), size, den3cif->data(), nact2, 1.0, dtensor->data(), size, "ci");
      cas_response::gemm("N", "N", size, nact2, nact4, 1.0, rdm3fderiv_->data(), size, den4cirdmt->data(), nact4, 1.0, dtensor->data(), size, "ci");

      {
        const size_t lena = ciwfn->det()->lena();
        const size_t lenb = ciwfn->det()->lenb();

        for (size_t ij = 0; ij != nact2; ++ij) {
          const size_t j = ij / nact;
          const size_t i = ij - j * nact;

          for (auto& iter : ciwfn->det()->phia(i, j)) {
            const size_t iaJ = iter.source;
            const size_t iaK = iter.target;
            const double sign = static_cast<double>(iter.sign);
            for (size_t ib = 0; ib != lenb; ++ib) {
              const size_t iK = ib + iaK * lenb;
              const size_t iJ = ib + iaJ * lenb;
              if ((iK - offset) < size && iK >= offset)
                (*out)[iJ] += sign * dtensor->element(iK - offset, ij);
            }
          }

          for (size_t ia = 0; ia != lena; ++ia) {
            for (auto& iter : ciwfn->det()->phib(i, j)) {
              const size_t ibJ = iter.source;
              const size_t ibK = iter.target;
              const double sign = static_cast<double>(iter.sign);
              const size_t iK = ibK + ia * lenb;
              const size_t iJ = ibJ + ia * lenb;
              if ((iK - offset) < size && iK >= offset)
                (*out)[iJ] += sign * dtensor->element(iK - offset, ij);
            }
          }
        }
      }
    }
  }

  return out;
}

#endif
