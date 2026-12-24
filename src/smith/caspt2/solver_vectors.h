// SPDX-License-Identifier: GPL-3.0-or-later
// Extracted from CASPT2.cc, copyright (C) 2014 Quantum Simulation Technologies, Inc.
#pragma once

// Host vector operations shared by the T solve, sequential lambda and
// block lambda in CASPT2.cc. Preserve the panel order of reductions.
#include <src/smith/caspt2/subspace_products.h>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace bagel { namespace SMITH { namespace CASPT2 {
namespace {

double mt_dot_parallel(const MultiTensor_<double>& a, const MultiTensor_<double>& b) {
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  double sum = 0.0;
  const size_t nsec = std::min(a.nref(), b.nref());
  for (size_t s = 0; s < nsec; ++s) {
    sum += a.fac(s) * b.fac(s);
    if (!a.at(s) || !b.at(s)) continue;
    RMAWindow<double>::visit_local(
        {&a.at(s)->storage_window(), &b.at(s)->storage_window()}, {},
        [&](size_t n, const std::vector<const double*>& in, const std::vector<double*>&) {
          if (!n) return;
          const double* pa = in[0];
          const double* pb = in[1];
          const size_t panels = 1 + (n - 1) / panel_rows;
          std::vector<double> partial(panels, 0.0);
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 8 && nth > 1)
#endif
          for (size_t k = 0; k < panels; ++k) {
            const size_t beg = k * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - beg);
            double loc = 0.0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:loc)
#endif
            for (size_t j = 0; j < len; ++j)
              loc += pa[beg + j] * pb[beg + j];
            partial[k] = loc;
          }
          for (size_t k = 0; k < panels; ++k) sum += partial[k];
        });
  }
  return sum;
}

double mt_norm_parallel(const MultiTensor_<double>& a) {
  return ::bagel::SMITH::CASPT2::parallel_norm_multitensor(a);
}

void mt_axpy_parallel(const double alpha, const MultiTensor_<double>& x, MultiTensor_<double>& y) {
  if (alpha == 0.0) return;
  const int nth = ::bagel::thread_budget::worker_threads();
  const size_t nsec = std::min(x.nref(), y.nref());
  for (size_t s = 0; s < nsec; ++s) {
    y.fac(s) += alpha * x.fac(s);
    if (!x.at(s) || !y.at(s)) continue;
    auto& ywin = y.at(s)->storage_window();
    RMAWindow<double>::visit_local(
        {&x.at(s)->storage_window()}, {&ywin},
        [nth, alpha](size_t n, const std::vector<const double*>& in, const std::vector<double*>& out) {
          const double* px = in[0];
          double* py = out[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
          for (size_t j = 0; j < n; ++j)
            py[j] += alpha * px[j];
        });
  }
}

void mt_scale_parallel(const double alpha, MultiTensor_<double>& x) {
  const int nth = ::bagel::thread_budget::worker_threads();
  for (size_t s = 0; s < x.nref(); ++s) {
    x.fac(s) *= alpha;
    if (!x.at(s)) continue;
    auto& xwin = x.at(s)->storage_window();
    RMAWindow<double>::visit_local(
        {&xwin}, {&xwin},
        [nth, alpha](size_t n, const std::vector<const double*>&, const std::vector<double*>& out) {
          double* px = out[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
          for (size_t j = 0; j < n; ++j)
            px[j] *= alpha;
        });
  }
}

void tensor_axpy_parallel(const double alpha, const Tensor_<double>& src, Tensor_<double>& dst,
                          bool overwrite=false) {
  if (alpha == 0.0 && !overwrite) return;
  const int nth = ::bagel::thread_budget::worker_threads();
  auto& dwin = dst.storage_window();
  RMAWindow<double>::visit_local(
      {&src.storage_window()}, {&dwin},
      [nth, alpha, overwrite](size_t n, const std::vector<const double*>& in, const std::vector<double*>& out) {
        const double* ps = in[0];
        double* pd = out[0];
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
        for (size_t j = 0; j < n; ++j)
          pd[j] = overwrite ? (alpha==0. ? 0. : alpha*ps[j]) : pd[j]+alpha*ps[j];
      });
}

bool mt_same_layout(const MultiTensor_<double>& a, const MultiTensor_<double>& b) {
  if (a.nref() != b.nref()) return false;
  for (size_t s = 0; s < a.nref(); ++s) {
    const auto xa = a.at(s), xb = b.at(s);
    if (static_cast<bool>(xa) != static_cast<bool>(xb)) return false;
    if (xa && !xa->same_storage_layout(*xb)) return false;
  }
  return true;
}

void mt_copy_parallel(const MultiTensor_<double>& src, MultiTensor_<double>& dst) {
  const int nth = ::bagel::thread_budget::worker_threads();
  const size_t nsec = std::min(src.nref(), dst.nref());
  for (size_t s = 0; s < nsec; ++s) {
    dst.fac(s) = src.fac(s);
    if (!src.at(s) || !dst.at(s)) continue;
    auto& dwin = dst.at(s)->storage_window();
    RMAWindow<double>::visit_local(
        {&src.at(s)->storage_window()}, {&dwin},
        [nth](size_t n, const std::vector<const double*>& in, const std::vector<double*>& out) {
          const double* ps = in[0];
          double* pd = out[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
          for (size_t j = 0; j < n; ++j)
            pd[j] = ps[j];
        });
  }
}

void mt_dots_parallel(const std::vector<std::shared_ptr<MultiTensor_<double>>>& basis,
                      const size_t beg,
                      const size_t count,
                      const MultiTensor_<double>& v,
                      std::vector<double>& dots_out) {
  dots_out.assign(count, 0.0);
  if (count == 0) return;
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  constexpr size_t max_chunk = 16;
  for (size_t c_off = 0; c_off < count; c_off += max_chunk) {
    const size_t m = std::min<size_t>(max_chunk, count - c_off);
    for (size_t s = 0; s < v.nref(); ++s) {
      const double vf = v.fac(s);
      for (size_t k = 0; k < m; ++k)
        dots_out[c_off + k] += basis[beg + c_off + k]->fac(s) * vf;
      if (!v.at(s)) continue;
      bool all_present = true;
      for (size_t k = 0; k < m; ++k) {
        if (!basis[beg + c_off + k]->at(s)) { all_present = false; break; }
      }
      if (!all_present) continue;
      std::vector<const RMAWindow<double>*> inputs;
      inputs.reserve(m + 1);
      for (size_t k = 0; k < m; ++k)
        inputs.push_back(&basis[beg + c_off + k]->at(s)->storage_window());
      inputs.push_back(&v.at(s)->storage_window());
      RMAWindow<double>::visit_local(
          inputs, {},
          [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>&) {
            if (!n) return;
            const size_t panels = 1 + (n - 1) / panel_rows;
            std::vector<double> partial(panels * m, 0.0);
            const double* vv = view[m];
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
            for (size_t p = 0; p < panels; ++p) {
              const size_t pbeg = p * panel_rows;
              const size_t len = std::min<size_t>(panel_rows, n - pbeg);
              double* outp = partial.data() + p * m;
              const double* vp = vv + pbeg;
              for (size_t k = 0; k < m; ++k) {
                const double* bp = view[k] + pbeg;
                double d = 0.0;
#ifdef _OPENMP
                #pragma omp simd reduction(+:d)
#endif
                for (size_t j = 0; j < len; ++j)
                  d += bp[j] * vp[j];
                outp[k] = d;
              }
            }
            for (size_t p = 0; p < panels; ++p) {
              const double* outp = partial.data() + p * m;
              for (size_t k = 0; k < m; ++k)
                dots_out[c_off + k] += outp[k];
            }
          });
    }
  }
}

void mt_axpy_combo_parallel(const std::vector<std::shared_ptr<MultiTensor_<double>>>& basis,
                            const std::vector<double>& coeffs,
                            MultiTensor_<double>& dst,
                            const double sign = 1.0) {
  const size_t count = std::min(basis.size(), coeffs.size());
  if (count == 0) return;
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  constexpr size_t max_chunk = 16;
  for (size_t c_off = 0; c_off < count; c_off += max_chunk) {
    const size_t m = std::min<size_t>(max_chunk, count - c_off);
    bool any_nz = false;
    for (size_t k = 0; k < m; ++k) {
      if (coeffs[c_off + k] != 0.0) { any_nz = true; break; }
    }
    if (!any_nz) continue;
    for (size_t s = 0; s < dst.nref(); ++s) {
      double fsum = 0.0;
      for (size_t k = 0; k < m; ++k)
        fsum += (sign * coeffs[c_off + k]) * basis[c_off + k]->fac(s);
      dst.fac(s) += fsum;
      if (!dst.at(s)) continue;
      bool all_present = true;
      for (size_t k = 0; k < m; ++k) {
        if (!basis[c_off + k]->at(s)) { all_present = false; break; }
      }
      if (!all_present) continue;
      std::vector<const RMAWindow<double>*> inputs;
      inputs.reserve(m);
      for (size_t k = 0; k < m; ++k)
        inputs.push_back(&basis[c_off + k]->at(s)->storage_window());
      std::vector<RMAWindow<double>*> outputs = {&dst.at(s)->storage_window()};
      RMAWindow<double>::visit_local(
          inputs, outputs,
          [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>& write) {
            if (!n) return;
            const size_t panels = 1 + (n - 1) / panel_rows;
            double* dp = write[0];
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
            for (size_t p = 0; p < panels; ++p) {
              const size_t pbeg = p * panel_rows;
              const size_t len = std::min<size_t>(panel_rows, n - pbeg);
              double* dout = dp + pbeg;
              for (size_t k = 0; k < m; ++k) {
                const double ck = sign * coeffs[c_off + k];
                if (ck == 0.0) continue;
                const double* bk = view[k] + pbeg;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j = 0; j < len; ++j)
                  dout[j] += ck * bk[j];
              }
            }
          });
    }
  }
}

double mt_combine_r_from_r0(const MultiTensor_<double>& r0,
                            const std::vector<std::shared_ptr<MultiTensor_<double>>>& sigma,
                            const std::vector<double>& alpha,
                            MultiTensor_<double>& r_out) {
  const size_t count = std::min(sigma.size(), alpha.size());
  if (count == 0) {
    mt_copy_parallel(r0, r_out);
    return mt_norm_parallel(r_out);
  }
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  constexpr size_t max_chunk = 16;
  double r_norm2 = 0.0;
  for (size_t c_off = 0; c_off < count; c_off += max_chunk) {
    const size_t m = std::min<size_t>(max_chunk, count - c_off);
    const bool is_first = (c_off == 0);
    const bool is_last = (c_off + m == count);
    for (size_t s = 0; s < r_out.nref(); ++s) {
      double fr = is_first ? r0.fac(s) : r_out.fac(s);
      for (size_t k = 0; k < m; ++k)
        fr += alpha[c_off + k] * sigma[c_off + k]->fac(s);
      r_out.fac(s) = fr;
      if (is_last) r_norm2 += fr * fr;
      if (!r_out.at(s) || !r0.at(s)) continue;
      bool all_present = true;
      for (size_t k = 0; k < m; ++k) {
        if (!sigma[c_off + k]->at(s)) { all_present = false; break; }
      }
      if (!all_present) continue;
      std::vector<const RMAWindow<double>*> inputs;
      inputs.reserve(m + (is_first ? 1 : 0));
      for (size_t k = 0; k < m; ++k)
        inputs.push_back(&sigma[c_off + k]->at(s)->storage_window());
      if (is_first)
        inputs.push_back(&r0.at(s)->storage_window());
      std::vector<RMAWindow<double>*> outputs = {&r_out.at(s)->storage_window()};
      RMAWindow<double>::visit_local(
          inputs, outputs,
          [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>& write) {
            if (!n) return;
            const size_t panels = 1 + (n - 1) / panel_rows;
            std::vector<double> partial(is_last ? panels : 0, 0.0);
            double* rp = write[0];
            const double* r0p = is_first ? view[m] : nullptr;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
            for (size_t p = 0; p < panels; ++p) {
              const size_t pbeg = p * panel_rows;
              const size_t len = std::min<size_t>(panel_rows, n - pbeg);
              double* ro = rp + pbeg;
              if (is_first) {
                const double* r0b = r0p + pbeg;
                const double a0 = alpha[0];
                const double* s0 = view[0] + pbeg;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j = 0; j < len; ++j)
                  ro[j] = r0b[j] + a0 * s0[j];
                for (size_t k = 1; k < m; ++k) {
                  const double ak = alpha[k];
                  if (ak == 0.0) continue;
                  const double* sk = view[k] + pbeg;
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t j = 0; j < len; ++j)
                    ro[j] += ak * sk[j];
                }
              } else {
                for (size_t k = 0; k < m; ++k) {
                  const double ak = alpha[c_off + k];
                  if (ak == 0.0) continue;
                  const double* sk = view[k] + pbeg;
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t j = 0; j < len; ++j)
                    ro[j] += ak * sk[j];
                }
              }
              if (is_last) {
                double loc = 0.0;
#ifdef _OPENMP
                #pragma omp simd reduction(+:loc)
#endif
                for (size_t j = 0; j < len; ++j)
                  loc += ro[j] * ro[j];
                partial[p] = loc;
              }
            }
            if (is_last) {
              for (size_t p = 0; p < panels; ++p)
                r_norm2 += partial[p];
            }
          });
    }
  }
  return std::sqrt(r_norm2);
}

double mt_max_abs_diff(const MultiTensor_<double>& a,
                       const MultiTensor_<double>& b,
                       double& max_ref_out,
                       const int max_sectors = -1) {
  max_ref_out = 0.0;
  double max_diff = 0.0;
  size_t nsec = std::min(a.nref(), b.nref());
  if (max_sectors >= 0)
    nsec = std::min<size_t>(nsec, static_cast<size_t>(max_sectors));
  for (size_t s = 0; s < nsec; ++s) {
    max_diff = std::max(max_diff, std::abs(a.fac(s) - b.fac(s)));
    max_ref_out = std::max(max_ref_out, std::abs(b.fac(s)));
    const auto ta = a.at(s);
    const auto tb = b.at(s);
    if (static_cast<bool>(ta) != static_cast<bool>(tb))
      throw std::runtime_error("mt_max_abs_diff: sector presence mismatch");
    if (!ta) continue;
    const size_t n = ta->storage_window().localsize();
    if (n != tb->storage_window().localsize())
      throw std::runtime_error("mt_max_abs_diff: sector size mismatch");
    const double* pa = ta->storage_window().local_data();
    const double* pb = tb->storage_window().local_data();
    for (size_t j = 0; j < n; ++j) {
      const double d = std::abs(pa[j] - pb[j]);
      if (d > max_diff) max_diff = d;
      const double rv = std::abs(pb[j]);
      if (rv > max_ref_out) max_ref_out = rv;
    }
  }
  return max_diff;
}

double apply_dview_update_mt(const ::bagel::SMITH::CASPT2::DenominatorView& dview,
                             const int istate,
                             const double shift2,
                             const MultiTensor_<double>& rhs,
                             MultiTensor_<double>& amp) {
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel = 4096;
  double sum2 = 0.0;
  for (size_t s = 0; s < amp.nref(); ++s)
    amp.fac(s) = 0.0;
  for (int iext = Excitations::arbs; iext < Excitations::total; ++iext) {
    const auto rtensor = rhs.at(iext);
    const auto dst = amp.at(iext);
    if (!rtensor || !dst) continue;
    RMAWindow<double>::visit_local(
        {&rtensor->storage_window()}, {&dst->storage_window()},
        [&](size_t n, const std::vector<const double*>& in, const std::vector<double*>& outp) {
          if (!n) return;
          const double* rp = in[0];
          double* op = outp[0];
          const size_t np = 1 + (n - 1) / panel;
          std::vector<double> partial(np, 0.0);
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(np >= 2 && nth > 1)
#endif
          for (size_t p = 0; p < np; ++p) {
            const size_t beg = p * panel;
            const size_t len = std::min<size_t>(panel, n - beg);
            double d_panel[panel];
            dview.fill_panel(istate, iext, beg, len, d_panel);
            double loc = 0.0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:loc)
#endif
            for (size_t j = 0; j < len; ++j) {
              const double dv = d_panel[j];
              const double val = rp[beg + j] * (-(1.0 / (dv * dv + shift2)));
              op[beg + j] = val;
              loc += val * val;
            }
            partial[p] = loc;
          }
          for (size_t p = 0; p < np; ++p) sum2 += partial[p];
        });
  }
  return std::sqrt(sum2);
}

} // namespace
} } } // namespace bagel::SMITH::CASPT2
