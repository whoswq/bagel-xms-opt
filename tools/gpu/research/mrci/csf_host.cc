// SPDX-License-Identifier: GPL-3.0-or-later
// FP64 block Davidson reductions. The long dimension is contiguous in every row.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>

namespace {
using Index = std::int64_t;

// Fixed groups make the order of the reduction independent of the thread
// count. Small inner tiles reuse the two histories from cache. No worker
// allocates memory or writes a coordinate belonging to another worker.
template<class Kernel>
int scan(Index n, int tile, int scratch_rows, int sums, double* result, Kernel kernel) noexcept {
  try {
    const int width = std::min(tile, 512);
    const Index tiles = (n+width-1)/width;
    const int groups = std::min<Index>(512, (n+8191)/8192);
    const int threads = std::min(groups, omp_get_max_threads());
    const Index stride = std::max(8, (sums+7)/8*8);
    const Index work = Index(scratch_rows)*width+8;
    std::vector<double> partial(groups*stride), scratch(work*threads);
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
    for (int g = 0; g < groups; ++g) {
      double* tmp = scratch.data()+work*omp_get_thread_num();
      double* sum = partial.data()+stride*g;
      for (Index t = tiles*g/groups; t < tiles*(g+1)/groups; ++t) {
        const Index first = t*width;
        kernel(first, int(std::min<Index>(width, n-first)), tmp, sum);
      }
    }
    for (int step = 1; step < groups; step *= 2)
      for (int g = 0; g+step < groups; g += 2*step)
        for (int i = 0; i < sums; ++i)
          partial[stride*g+i] += partial[stride*(g+step)+i];
    if (sums) std::copy_n(partial.data(), sums, result);
    return 0;
  } catch (...) {
    return -1;
  }
}

// Accumulate a short strip of several output rows in registers. Each source
// strip is shared across rows and each output is stored only once. Seed
// from the first column (k >= 1), keeping the original FP64 addition order.
template<int R>
inline void combine_rows(int k, int count, const double* weight, const double* src,
                         Index ld, double* dst) {
  constexpr int width = 8;
  int b = 0;
  for (; b+width <= count; b += width) {
    double z[R][width];
    for (int i = 0; i < R; ++i) {
      const double w = weight[i*k];
      #pragma omp simd
      for (int t = 0; t < width; ++t) z[i][t] = 0. + w*src[b+t];
    }
    for (int j = 1; j < k; ++j) {
      const double* x = src+ld*j+b;
      for (int i = 0; i < R; ++i) {
        const double w = weight[i*k+j];
        #pragma omp simd
        for (int t = 0; t < width; ++t) z[i][t] += w*x[t];
      }
    }
    for (int i = 0; i < R; ++i) std::copy_n(z[i], width, dst+i*count+b);
  }
  for (int i = 0; i < R; ++i) {
    double* y = dst+i*count;
    for (int t = b; t < count; ++t) {
      double z = 0.;
      for (int j = 0; j < k; ++j) z += weight[i*k+j]*src[ld*j+t];
      y[t] = z;
    }
  }
}

void combine(int rows, int k, int count, const double* weight, const double* src,
             Index ld, double* dst) {
  // Limit the number of concurrent long streams. Long rows with the same
  // 4 KiB page offset can also repeatedly evict each other from cache.
  constexpr int block = 5;
  if (k <= 32 && (ld <= count || ld % 512 != 0)) {
    while (rows >= block) {
      combine_rows<block>(k, count, weight, src, ld, dst);
      rows -= block;
      weight += block*k;
      dst += block*count;
    }
  }
  if (!rows) return;

  // The original streaming loop handles partial panels and wide histories.
  std::fill_n(dst, rows*count, 0.);
  int j = 0;
  for (; j+3 < k; j += 4) {
    const double* x = src+ld*j;
    for (int i = 0; i < rows; ++i) {
      double* y = dst+count*i;
      const double* w = weight+i*k+j;
      #pragma omp simd
      for (int t = 0; t < count; ++t) {
        double z = y[t];
        z += w[0]*x[t];
        z += w[1]*x[ld+t];
        z += w[2]*x[2*ld+t];
        z += w[3]*x[3*ld+t];
        y[t] = z;
      }
    }
  }
  for (; j < k; ++j) {
    const double* x = src+ld*j;
    for (int i = 0; i < rows; ++i) {
      double* y = dst+count*i;
      const double w = weight[i*k+j];
      #pragma omp simd
      for (int t = 0; t < count; ++t) y[t] += w*x[t];
    }
  }
}

// One SIMD pass over two panels, reusing both sets of rows. The dot
// products are independent. The last rows use 1x3, 3x1 or 1x1 blocks.
template<int L, int R>
inline void dots(int count, const double* x, Index ld, const double* y, Index rd,
                 double* out, int rows) {
  double s00 = 0., s01 = 0., s02 = 0., s10 = 0., s11 = 0., s12 = 0.;
  double s20 = 0., s21 = 0., s22 = 0.;
  #pragma omp simd reduction(+:s00,s01,s02,s10,s11,s12,s20,s21,s22)
  for (int t = 0; t < count; ++t) {
    s00 += x[t]*y[t];
    if constexpr (R == 3) {
      s01 += x[t]*y[rd+t];
      s02 += x[t]*y[2*rd+t];
    }
    if constexpr (L == 3) {
      s10 += x[ld+t]*y[t];
      s20 += x[2*ld+t]*y[t];
      if constexpr (R == 3) {
        s11 += x[ld+t]*y[rd+t];
        s12 += x[ld+t]*y[2*rd+t];
        s21 += x[2*ld+t]*y[rd+t];
        s22 += x[2*ld+t]*y[2*rd+t];
      }
    }
  }
  out[0] += s00;
  if constexpr (R == 3) {
    out[1] += s01;
    out[2] += s02;
  }
  if constexpr (L == 3) {
    out[rows] += s10;
    out[2*rows] += s20;
    if constexpr (R == 3) {
      out[rows+1] += s11;
      out[rows+2] += s12;
      out[2*rows+1] += s21;
      out[2*rows+2] += s22;
    }
  }
}

template<int R>
inline void overlap_columns(int roots, int rows, int count, const double* left, Index ld,
                            const double* right, Index rd, double* out) {
  int i = 0;
  for (; i+2 < roots; i += 3)
    dots<3, R>(count, left+ld*i, ld, right, rd, out+i*rows, rows);
  for (; i < roots; ++i)
    dots<1, R>(count, left+ld*i, ld, right, rd, out+i*rows, rows);
}

void overlap(int roots, int rows, int count, const double* left, Index ld,
             const double* right, Index rd, double* out) {
  int j = 0;
  for (; j+2 < rows; j += 3)
    overlap_columns<3>(roots, rows, count, left, ld, right+rd*j, rd, out+j);
  for (; j < rows; ++j)
    overlap_columns<1>(roots, rows, count, left, ld, right+rd*j, rd, out+j);
}

// A spatial slot maps to a whole spin row. Gather owns output slots.
// Scatter owns destination rows, preserving input order for repeated slots
// and avoiding an atomic operation or a temporary table for every CSF.
template<class Real>
void transfer(Real* x, Real* panel, const std::int32_t* address, const double* weight,
              Index size, Index spin, Index slots, Index width, Index outer, Index inner,
              Index stride, bool write) {
  const auto workers = std::min<Index>(omp_get_max_threads(), 1+(slots*spin-1)/65536);
  if (!write) {
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (Index i = 0; i < slots; ++i) {
      const Real w = static_cast<Real>(weight[i]);
      const Real* src = x+spin*address[i];
      Real* dst = panel+spin*i;
      #pragma omp simd
      for (Index k = 0; k < spin; ++k) dst[k] = w*src[k];
    }
    return;
  }
  // Each worker scans the compact address table once. Small spin spaces
  // are quicker serially than with many threads repeating that scan.
  const int threads = std::min<Index>({workers, size, 1+spin/8});
  const bool packed = stride == 1 && inner == spin && outer == width*spin;
  #pragma omp parallel num_threads(threads) if(threads > 1)
  {
    const Index tid = omp_get_thread_num(), nt = omp_get_num_threads();
    const Index first = size*tid/nt, last = size*(tid+1)/nt;
    for (Index i = 0; i < slots; ++i) {
      const Index dest = address[i];
      if (dest < first || dest >= last) continue;
      const Real w = static_cast<Real>(weight[i]);
      Real* dst = x+spin*dest;
      const Real* src = panel+(packed ? spin*i : (i/width)*outer+(i%width)*inner);
      if (stride == 1) {
        #pragma omp simd
        for (Index k = 0; k < spin; ++k) dst[k] += w*src[k];
      } else {
        #pragma omp simd
        for (Index k = 0; k < spin; ++k) dst[k] += w*src[k*stride];
      }
    }
  }
}
} // namespace

extern "C" int csf_host_transfer(void* x, void* panel, const std::int32_t* address,
                                 const double* weight, Index size, Index spin, Index slots,
                                 Index width, Index outer, Index inner, Index stride,
                                 int single, int write) {
  // Reject every invalid spatial index before writing even one element.
  int invalid = 0;
  #pragma omp simd reduction(|:invalid)
  for (Index i = 0; i < slots; ++i)
    invalid |= address[i] < 0 || address[i] >= size;
  if (invalid || !slots) return invalid;
  if (single)
    transfer(static_cast<float*>(x), static_cast<float*>(panel), address, weight,
             size, spin, slots, width, outer, inner, stride, write);
  else
    transfer(static_cast<double*>(x), static_cast<double*>(panel), address, weight,
             size, spin, slots, width, outer, inner, stride, write);
  return 0;
}

// The FP32 tile is also the DMA buffer. Fuse the FP64 shift into its
// unpack so the large output is written once and never read back here.
extern "C" void csf_host_pack(Index n, const double* x, float* tile) {
  #pragma omp parallel for simd schedule(static) if(n >= 65536)
  for (Index i = 0; i < n; ++i) tile[i] = static_cast<float>(x[i]);
}

extern "C" void csf_host_unpack(Index n, const float* tile, const double* x, double c, double* y) {
  #pragma omp parallel for simd schedule(static) if(n >= 65536)
  for (Index i = 0; i < n; ++i) y[i] = c*x[i]+static_cast<double>(tile[i]);
}

// Remove the large common energy before rounding an image. For reduced
// transfers, restore the closed-shell term using the FP64 input as usual.
extern "C" void csf_host_shift_pack(Index n, const void* tile, int reduced, const double* x,
                                    double c, double shift, float* y) {
  if (reduced) {
    const auto* image = static_cast<const float*>(tile);
    #pragma omp parallel for simd schedule(static) if(n >= 65536)
    for (Index i = 0; i < n; ++i) y[i] = static_cast<float>(c*x[i]+image[i]-shift*x[i]);
  } else {
    const auto* image = static_cast<const double*>(tile);
    #pragma omp parallel for simd schedule(static) if(n >= 65536)
    for (Index i = 0; i < n; ++i) y[i] = static_cast<float>(image[i]-shift*x[i]);
  }
}

extern "C" int csf_host_projection32(Index n, int roots, int end, int tile, const double* v,
                                      const float* image, double* result) {
  return scan(n, tile, roots, roots*end, result, [=](Index start, int count, double* h, double* sum) {
    for (int j = 0; j < roots; ++j) std::copy_n(image+n*j+start, count, h+count*j);
    overlap(roots, end, count, h, count, v+start, n, sum);
  });
}

extern "C" int csf_host_projection(Index n, int rows, int end, int tile, double shift,
                                    const double* v, double* hv, double* result) {
  const int roots = end-rows;
  return scan(n, tile, 0, roots*end, result, [=](Index start, int count, double*, double* sum) {
    for (int i = rows; i < end; ++i) {
      const double* x = v+n*i+start;
      double* y = hv+n*i+start;
      #pragma omp simd
      for (int t = 0; t < count; ++t) y[t] -= shift*x[t];
    }
    overlap(roots, end, count, hv+n*rows+start, n, v+start, n, sum);
  });
}

namespace {
template<bool split>
int residual(Index n, int rows, int roots, int tile, int restart, double* v, double* hv,
             const double* rot, const double* w, double shift, const double* diag, Index inc,
             double* trial, double* result, int anchors, int retained, float* tail) {
  const int width = restart ? retained : rows;
  const int base = roots*(1+2*width);
  const int extra = split && restart ? retained-anchors : 0;
  return scan(n, tile, 2*retained+(split ? rows : 0), base+extra*width, result,
              [=](Index start, int count, double* x, double* sum) {
    double* y = x+retained*count;
    double* a = v+start;
    double* h = hv+start;
    double* z = trial+start;
    Index ld = n, vd = n;
    combine(retained, rows, count, rot, a, n, x);
    if constexpr (split) {
      // Expand just this interval for the Ritz image and ordinary overlaps.
      h = y+retained*count;
      ld = count;
      for (int j = 0; j < anchors; ++j)
        std::copy_n(hv+n*j+start, count, h+ld*j);
      for (int j = anchors; j < rows; ++j)
        std::copy_n(tail+n*(j-anchors)+start, count, h+ld*j);
    }
    combine(retained, rows, count, rot, h, ld, y);
    // trial may alias the discarded rows of v. Both old panels have been
    // consumed for this interval before any history or trial row is written.
    if (restart) {
      for (int i = 0; i < retained; ++i) {
        std::copy_n(x+count*i, count, a+n*i);
        if (i < anchors) {
          std::copy_n(y+count*i, count, hv+n*i+start);
        } else {
          float* target = tail+n*(i-anchors)+start;
          double* values = y+count*i;
          #pragma omp simd
          for (int t = 0; t < count; ++t) {
            const float stored = static_cast<float>(values[t]);
            target[t] = stored;
            values[t] = stored;
          }
        }
      }
      // Use the rotated tiles directly. The auxiliary images in y have
      // been rounded exactly as they are in the compressed history.
      a = x;
      h = y;
      vd = ld = count;
      if (extra) overlap(extra, width, count, h+ld*anchors, ld, a, vd, sum+base);
    }
    for (int i = 0; i < roots; ++i) {
      const double* u = x+count*i;
      const double* f = y+count*i;
      const double energy = w[i]+shift;
      double norm = 0.;
      #pragma omp simd reduction(+:norm)
      for (int t = 0; t < count; ++t) {
        const double r = f[t]-w[i]*u[t];
        norm += r*r;
        z[n*i+t] = r/std::min(energy-diag[(start+t)*inc], -0.07);
      }
      sum[i] += norm;
    }
    overlap(roots, width, count, z, n, h, ld, sum+roots*(1+width));
    overlap(roots, width, count, z, n, a, vd, sum+roots);
  });
}
} // namespace

extern "C" int csf_host_residual(Index n, int rows, int roots, int tile, int restart,
                                  double* v, double* hv, const double* rot, const double* w,
                                  double shift, const double* diag, Index inc, double* trial,
                                  double* result) {
  return residual<false>(n, rows, roots, tile, restart, v, hv, rot, w, shift, diag,
                         inc, trial, result, roots, roots, nullptr);
}

extern "C" int csf_host_residual32(Index n, int rows, int roots, int tile, int restart,
                                    double* v, double* hv, const double* rot, const double* w,
                                    double shift, const double* diag, Index inc, double* trial,
                                    double* result, int retained, float* tail) {
  return residual<true>(n, rows, roots, tile, restart, v, hv, rot, w, shift, diag,
                        inc, trial, result, roots, retained, tail);
}

extern "C" int csf_host_project_out(Index n, int rows, int roots, int tile, const double* v,
                                     double* trial, const int* active, const double* b,
                                     double* result) {
  return scan(n, tile, roots, roots*(rows+roots), result,
              [=](Index start, int count, double* tmp, double* sum) {
    double* z = trial+start;
    combine(roots, rows, count, b, v+start, n, tmp);
    // active is strictly increasing, so a compacted row cannot overwrite
    // the source of a later row.
    for (int i = 0; i < roots; ++i) {
      const double* source = z+n*active[i];
      double* dest = z+n*i;
      #pragma omp simd
      for (int t = 0; t < count; ++t) dest[t] = source[t]-tmp[i*count+t];
    }
    overlap(roots, rows, count, z, n, v+start, n, sum);
    overlap(roots, roots, count, z, n, z, n, sum+roots*rows);
  });
}

extern "C" int csf_host_normalize(Index n, int rows, int roots, int rank, int tile,
                                   double* v, double* trial, const double* b2,
                                   const double* rotation, int again) {
  return scan(n, tile, roots, 0, nullptr, [=](Index start, int count, double* tmp, double*) {
    double* a = v+start;
    double* z = trial+start;
    if (again) {
      combine(roots, rows, count, b2, a, n, tmp);
      for (int i = 0; i < roots; ++i) {
        #pragma omp simd
        for (int t = 0; t < count; ++t) z[n*i+t] -= tmp[i*count+t];
      }
    }
    combine(rank, roots, count, rotation, z, n, tmp);
    for (int i = 0; i < rank; ++i) std::copy_n(tmp+i*count, count, a+n*(rows+i));
  });
}

// Replace only the leading output rows. Read all old rows for a coordinate
// tile before writing it, even when a rectangular rotation drops directions.
extern "C" int csf_host_rotate(Index n, int rows, int roots, int tile, double* v,
                                const double* rot, const void* updates, Index stride, int single) {
  return scan(n, tile, roots, 0, nullptr, [=](Index start, int count, double* tmp, double*) {
    combine(roots, rows, count, rot, v+start, n, tmp);
    for (int i = 0; i < roots; ++i) {
      const double* x = tmp+i*count;
      double* y = v+n*i+start;
      if (!updates) {
        std::copy_n(x, count, y);
      } else if (single) {
        const float* d = static_cast<const float*>(updates)+stride*i+start;
        #pragma omp simd
        for (int t = 0; t < count; ++t) y[t] = x[t]+d[t];
      } else {
        const double* d = static_cast<const double*>(updates)+stride*i+start;
        #pragma omp simd
        for (int t = 0; t < count; ++t) y[t] = x[t]+d[t];
      }
    }
  });
}

// Keep the full nonsymmetric projection for the physical consistency checks.
// These images are shifted once and used by the subsequent rotation.
extern "C" int csf_host_verify_project(Index n, int roots, int tile, double shift,
                                       const double* v, double* hv, double* result) {
  return scan(n, tile, 0, 2*roots*roots, result, [=](Index start, int count, double*, double* sum) {
    const double* x = v+start;
    double* y = hv+start;
    for (int i = 0; i < roots; ++i) {
      #pragma omp simd
      for (int t = 0; t < count; ++t) y[n*i+t] -= shift*x[n*i+t];
    }
    overlap(roots, roots, count, x, n, x, n, sum);
    overlap(roots, roots, count, x, n, y, n, sum+roots*roots);
  });
}

// Use explicit long residuals. Subtracting projected norms instead would
// lose the small physical residual to cancellation near convergence.
extern "C" int csf_host_verify_rotate(Index n, int roots, int tile, double* v, const double* hv,
                                      const double* rot, const double* w, double* result) {
  return scan(n, tile, 2*roots, roots*(1+roots), result,
              [=](Index start, int count, double* x, double* sum) {
    double* y = x+roots*count;
    combine(roots, roots, count, rot, v+start, n, x);
    combine(roots, roots, count, rot, hv+start, n, y);
    for (int i = 0; i < roots; ++i) {
      double norm = 0.;
      const double* u = x+i*count;
      const double* f = y+i*count;
      double* z = v+n*i+start;
      #pragma omp simd reduction(+:norm)
      for (int t = 0; t < count; ++t) {
        const double r = f[t]-w[i]*u[t];
        norm += r*r;
        z[t] = u[t];
      }
      sum[i] += norm;
    }
    overlap(roots, roots, count, x, count, x, count, sum+roots);
  });
}

extern "C" int csf_host_sector_overlap(Index n, int roots, int rows, int tile, Index first,
                                       Index length, const double* source, const double* v,
                                       double* result) {
  return scan(length, tile, 0, roots*rows, result,
              [=](Index start, int count, double*, double* sum) {
    overlap(roots, rows, count, source+first+start, n, v+first+start, n, sum);
  });
}
