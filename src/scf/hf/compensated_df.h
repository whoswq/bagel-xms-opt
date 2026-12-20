// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/df/df.h>
#include <src/scf/hf/rhf_backend.h>
#include <src/util/f77.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace bagel {

// Independent reference for real, single-rank RHF. Keep the original
// metric, three-center integrals and eigensolver. Only the application of
// the inverse half needs extra precision when large terms cancel.
class CompensatedDF final : public RHFBackend {
  std::shared_ptr<const DFDist> df_;
  const int q_, bits_;
  std::vector<double> high_, low_;

  // Quantize a row of M or a column of B on a common power-of-two grid.
  // With 2*bits + ceil(log2(q)) <= 53, every partial sum of high*high
  // is exact in binary64 (for normal physical magnitudes).
  void split(const double* x, double* hi, double* lo, int stride) const {
    double peak = 0.;
    for (int i = 0; i < q_; ++i) peak = std::max(peak, std::abs(x[size_t(i)*stride]));
    const int shift = peak ? bits_ - 1 - std::ilogb(peak) : 0;
    const double scale = std::ldexp(1., std::min(shift, 1023));
    for (int i = 0; i < q_; ++i) {
      const size_t p = size_t(i)*stride;
      hi[p] = std::nearbyint(x[p]*scale)/scale;
      lo[p] = x[p] - hi[p];
    }
  }

  // Accumulate M_lo B + M_hi B_lo separately from the leading dot.
  // Bound temporary storage independently of the number of AO pairs.
  void whiten(const double* b, double* out, size_t cols) const {
    const size_t tile = std::min<size_t>(cols, 2048);
    std::vector<double> hi(tile*q_), lo(hi.size()), tail(hi.size());
    for (size_t start = 0; start < cols; start += tile) {
      const int width = std::min(tile, cols-start);
      const auto src = b + start*q_;
      auto dst = out + start*q_;
      #pragma omp parallel for
      for (int j = 0; j < width; ++j) {
        const size_t off = size_t(j)*q_;
        split(src+off, hi.data()+off, lo.data()+off, 1);
      }
      dgemm_("N","N", q_,width,q_, 1.,high_.data(),q_,hi.data(),q_, 0.,dst,q_);
      dgemm_("N","N", q_,width,q_, 1.,low_.data(),q_,src,q_, 0.,tail.data(),q_);
      dgemm_("N","N", q_,width,q_, 1.,high_.data(),q_,lo.data(),q_, 1.,tail.data(),q_);
      #pragma omp parallel for
      for (size_t i = 0; i < size_t(width)*q_; ++i) dst[i] += tail[i];
    }
  }

  void diagonalize(DistMatrix& a, VectorB& eig) override { a.diagonalize(eig); }

  std::shared_ptr<const Matrix> fock(const Matrix& core, const Matrix& density, const MatView* occupied,
                                     const Matrix*, std::shared_ptr<const Matrix>&) override {
    auto out = core.clone();
    auto exchange = [&](const MatView& c, double scale) {
      auto raw = df_->compute_half_transform(c);
      auto half = raw->clone();
      whiten(raw->block(0)->data(), half->block(0)->data(), raw->size()/q_);
      *out += *half->form_2index(half, scale);
    };
    if (occupied) {
      exchange(*occupied, -1.);
    } else {
      // Same fractional atomic occupations as Fock<1>.
      auto guess = density.copy();
      *guess *= -1.;
      VectorB eig(core.ndim());
      guess->diagonalize(eig);
      int k = 0;
      for (; k < core.ndim() && eig[k] < -1.e-8; ++k) {
        const double w = std::sqrt(-eig[k]);
        for (int i = 0; i < core.ndim(); ++i) guess->element(i,k) *= w;
      }
      if (!k) return core.copy();
      exchange(guess->slice(0,k), -.5);
    }
    // J = B^T M M B D. Avoid a rounded intermediate inverse M M.
    auto rho = df_->compute_cd(density.copy(), nullptr, 0);
    std::vector<double> tmp(q_);
    whiten(rho->data(), tmp.data(), 1);
    whiten(tmp.data(), rho->data(), 1);
    *out += *df_->compute_Jop_from_cd(rho);
    *out += core;
    out->fill_upper_conjg();
    return out;
  }

 public:
  explicit CompensatedDF(std::shared_ptr<const DFDist> df)
      : df_(df), q_(df->naux()), bits_((std::numeric_limits<double>::digits -
          int(std::ceil(std::log2(q_))))/2), high_(size_t(q_)*q_), low_(high_.size()) {
    const auto m = df->data2()->data();
    #pragma omp parallel for
    for (int i = 0; i < q_; ++i) split(m+i, high_.data()+i, low_.data()+i, q_);
  }
};

}  // namespace bagel
