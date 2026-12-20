// SPDX-License-Identifier: GPL-3.0-or-later
// All lengths and exponents are in atomic units.
#pragma once
#include <src/integral/cuda/device_basis.cuh>

namespace bagel {
namespace gpu {
template <int N>
struct Roots;
template <int A, int B, int C>
struct Contract;

template <int N>
__device__ void interpolate(double t, int r, const double* ax, const double* aw, const double* x, const double* w,
                            double& u, double& weight) {
  if (t >= 64.) {
    double s = 1. / sqrt(t);
    u = ax[r] * s * s;
    weight = aw[r] * s;
    return;
  }
  int interval = int(t * 0.5);
  int pos = 12 * (interval * N + r);
  t = t - 2 * interval - 1.;
  double a = 0, b = 0, c = 0, d = 0;
#pragma unroll
  for (int k = 11; k > 0; --k) {
    double f = 2 * t * a - b + x[pos + k], g = 2 * t * c - d + w[pos + k];
    b = a;
    a = f;
    d = c;
    c = g;
  }
  u = t * a - b + 0.5 * x[pos];
  weight = t * c - d + 0.5 * w[pos];
}

#include "rys_tables.inc"

// Joint Gaussian moments along a single Cartesian axis. Transfer powers
// to the second AO after building the AO-product and auxiliary moments.
template <int A, int B, int C>
struct Moments {
  double m[B + 1][A + B + 1][C + 1];
  __device__ __forceinline__ double operator()(int i, int j, int k) const { return m[j][i][k]; }
  __device__ __forceinline__ void build(double x, double y, double ab, double xx, double yy, double xy) {
    m[0][0][0] = 1;
#pragma unroll
    for (int k = 1; k <= C; ++k) m[0][0][k] = y * m[0][0][k - 1] + (k > 1 ? (k - 1) * yy * m[0][0][k - 2] : 0.);
#pragma unroll
    for (int i = 1; i <= A + B; ++i) {
#pragma unroll
      for (int k = 0; k <= C; ++k)
        m[0][i][k] = x * m[0][i - 1][k] + (i > 1 ? (i - 1) * xx * m[0][i - 2][k] : 0.) +
                     (k ? k * xy * m[0][i - 1][k - 1] : 0.);
    }
#pragma unroll
    for (int j = 1; j <= B; ++j) {
#pragma unroll
      for (int i = 0; i <= A + B - j; ++i) {
#pragma unroll
        for (int k = 0; k <= C; ++k) m[j][i][k] = m[j - 1][i + 1][k] + ab * m[j - 1][i][k];
      }
    }
  }
};

struct Pair {
  int a, b;
};
// ERIBatch_Base::compute_ssss uses the distance between the two center
// lines. The auxiliary shell is paired with a dummy at the origin. For
// the metric both lines pass through the origin, so the distance is zero.
__device__ inline double line_distance2(const Shell& a, const Shell& b, const Shell& c) {
  const double x = a.xyz[0] - b.xyz[0], y = a.xyz[1] - b.xyz[1], z = a.xyz[2] - b.xyz[2];
  // Do not fuse just one product of a difference for parallel lines.
  const double nx = __dmul_rn(c.xyz[1], z) - __dmul_rn(c.xyz[2], y);
  const double ny = __dmul_rn(c.xyz[2], x) - __dmul_rn(c.xyz[0], z);
  const double nz = __dmul_rn(c.xyz[0], y) - __dmul_rn(c.xyz[1], x);
  const double norm = sq(nx) + sq(ny) + sq(nz);
  if (norm == 0.) return 0.;
  const double dot = nx * (c.xyz[0] - a.xyz[0]) + ny * (c.xyz[1] - a.xyz[1]) + nz * (c.xyz[2] - a.xyz[2]);
  return sq(dot) / norm;
}

__device__ inline bool screen(double estimate, double p, double q, double distance2, bool inclusive) {
  constexpr double cutoff = PRIM_SCREEN_THRESH / 2.;  // DFIntTask uses max_density = 2.
  if (estimate < cutoff) return true;
  const double t = p * q / (p + q) * distance2;
  // F0(t) >= 1/(1+t). Integrating 1-t*x*x on [0,min(1,1/sqrt(t))]
  // already gives this lower bound. Only borderline pairs need erf.
  if (estimate > cutoff * (1. + t)) return false;
  if (t > 1.e-8) estimate *= 0.5 * sqrt(pi) * erf(sqrt(t)) / sqrt(t);
  return inclusive ? estimate <= cutoff : estimate < cutoff;
}

// One contracted shell triple per thread. Dummy exponents in the two-center
// case have unit screening exponent, as in ERIBatch_Base::rnd.
// Preserve the coalescing and primitive-loop divergence of actual warps.
// Sample the same job indices even when the two block sizes differ.
__device__ inline size_t probe_job(size_t id, size_t count, size_t total) {
  if (count == total) return id;
  const size_t warps = (count + warpSize - 1) / warpSize;
  return (id / warpSize * (total / warpSize) / warps) * warpSize + id % warpSize;
}

template <int A, int B, int C, bool Slice>
__global__ void eri(const Shell* ao, const Primitive* ap, const Pair* pairs, const Shell* aux, const Primitive* cp,
                    int nc, size_t jobs, double* dst, size_t base, int ld, int q0, bool metric, double* sample, size_t total) {
  constexpr int rank = (A + B + C) / 2 + 1;
  constexpr int na = 2 * A + 1, nb = 2 * B + 1, ns = 2 * C + 1;
  const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= jobs) return;
  const size_t job = sample ? probe_job(id, jobs, total) : id;
  const Pair pair = pairs[job / nc];
  const Shell a = ao[pair.a], b = ao[pair.b], c = aux[job % nc];
  constexpr int width = Slice ? 1 : na;
  double sums[width * nb * ns] = {};
  double r2 = 0;
  for (int d = 0; d < 3; d++) r2 += sq(a.xyz[d] - b.xyz[d]);
  // set_swap_info interchanges the bra and ket for an all-s quartet.
  constexpr bool swap = A + B + C == 0;
  const double line2 = metric ? 0. : line_distance2(a, b, c);
  const double pm = a.minimum + b.minimum;
  const double abm = a.minimum * (metric ? 1. : b.minimum);
  const double min_overlap = exp(-r2 * (a.minimum * b.minimum / pm));
  for (int ia = a.first; ia < a.first + a.count; ++ia)
    for (int ib = b.first; ib < b.first + b.count; ++ib) {
      Primitive pa = ap[ia], pb = ap[ib];
      double p = pa.exponent + pb.exponent;
      double e = exp(-r2 * (pa.exponent * pb.exponent / p));
      const double estimate = bound(c.minimum, p, c.minimum * pa.exponent * (metric ? 1. : pb.exponent), e);
      if (screen(estimate, c.minimum, p, line2, !swap)) continue;
      double center[3], dist = 0;
      for (int d = 0; d < 3; ++d) {
        center[d] = (pa.exponent * a.xyz[d] + pb.exponent * b.xyz[d]) / p;
        dist += sq(center[d] - c.xyz[d]);
      }
      for (int ic = c.first; ic < c.first + c.count; ic++) {
        Primitive pc = cp[ic];
        const double q = pc.exponent;
        if (screen(bound(q, pm, q * abm, min_overlap), q, pm, line2, swap)) continue;
        const double t = p * q / (p + q) * dist;
        double pref = 2 * pi * pi * sqrt(pi) * e / (p * q * sqrt(p + q)) * pa.weight * pb.weight * pc.weight;
#pragma unroll 1
        for (int r = 0; r < rank; ++r) {
          double u, w;
          if (A + B + C == 0) {
            u = 0.;
            w = t < 1e-8 ? 1. : 0.5 * sqrt(pi) * erf(sqrt(t)) / sqrt(t);
          } else
            Roots<rank>::get(t, r, u, w);
          const double h = u / (p + q);
          Moments<A, B, C> v[3];
#pragma unroll
          for (int d = 0; d < 3; ++d) {
            double delta = (c.xyz[d] - center[d]) * h;
            v[d].build(center[d] - a.xyz[d] + q * delta, -p * delta, a.xyz[d] - b.xyz[d], (1. - q * h) / (2 * p),
                       (1. - p * h) / (2 * q), 0.5 * h);
          }
          Contract<A, B, C>::template add<Slice>(v[0], v[1], v[2], pref * w, sums, blockIdx.y);
        }
      }
    }
#pragma unroll
  for (int j = 0; j < nb; ++j) {
#pragma unroll
    for (int ii = 0; ii < width; ++ii) {
      const int i = Slice ? int(blockIdx.y) : ii;
      if (!sample && pair.a == pair.b && i > j) continue;
      int mu = a.offset + i, nu = b.offset + j;
      size_t col = metric ? mu : triangle(max(mu, nu)) + min(mu, nu) - base;
      double* out = sample ? sample + ((id * nb + j) * na + i) * ns
                           : dst + col * ld + (c.offset - q0);
#pragma unroll
      for (int k = 0; k < ns; ++k) out[k] = sums[(j * width + ii) * ns + k];
    }
  }
}

// Apply -1/2 d^2/dx^2 to the second Gaussian before the spherical projection.
template <class Axis>
struct KineticAxis {
  const Axis& m;
  double b;
  __device__ double operator()(int i, int j, int k) const {
    return b * (2 * j + 1) * m(i, j, k) - 2 * b * b * m(i, j + 2, k) -
           (j > 1 ? 0.5 * j * (j - 1) * m(i, j - 2, k) : 0.);
  }
};

template <int A, int B, bool Slice>
__global__ void core_integrals(const Shell* shells, const Primitive* prim, const Pair* pairs, int count,
                               const Nucleus* nuclei, int natom, int n, double* overlap, double* kinetic,
                               double* potential, double* sample, size_t total) {
  constexpr int na = 2 * A + 1, nb = 2 * B + 1, rank = (A + B) / 2 + 1;
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= count) return;
  Pair pair = pairs[sample ? probe_job(id, count, total) : id];
  Shell a = shells[pair.a], b = shells[pair.b];
  constexpr int width = Slice ? 1 : na;
  double s[width * nb] = {}, t[width * nb] = {}, v[width * nb] = {};
  double r2 = 0;
  for (int d = 0; d < 3; ++d) r2 += sq(a.xyz[d] - b.xyz[d]);
  for (int ia = a.first; ia < a.first + a.count; ++ia)
    for (int ib = b.first; ib < b.first + b.count; ++ib) {
      Primitive pa = prim[ia], pb = prim[ib];
      double p = pa.exponent + pb.exponent, ab = pa.exponent * pb.exponent;
      double e = exp(-r2 * (ab / p)), w = pa.weight * pb.weight;
      double center[3];
      using Axis = Moments<A, B + 2, 0>;
      Axis m[3];
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        center[d] = (pa.exponent * a.xyz[d] + pb.exponent * b.xyz[d]) / p;
        m[d].build(center[d] - a.xyz[d], 0., a.xyz[d] - b.xyz[d], 0.5 / p, 0., 0.);
      }
      const double pref = e * w * (pi / p) * sqrt(pi / p);
      using Sum = Contract<A, B, 0>;
      Sum::template add<Slice>(m[0], m[1], m[2], pref, s, blockIdx.y);
      Sum::template add<Slice>(KineticAxis<Axis>{m[0], pb.exponent}, m[1], m[2], pref, t, blockIdx.y);
      Sum::template add<Slice>(m[0], KineticAxis<Axis>{m[1], pb.exponent}, m[2], pref, t, blockIdx.y);
      Sum::template add<Slice>(m[0], m[1], KineticAxis<Axis>{m[2], pb.exponent}, pref, t, blockIdx.y);
      double norm = pow(4. * ab / (pi * pi), 0.75);
      for (int z = 0; z < natom; ++z) {
        Nucleus c = nuclei[z];
        double dist = 0.;
        for (int d = 0; d < 3; ++d) dist += sq(center[d] - c.xyz[d]);
        double arg = p * dist, fac = -2. * c.charge * pi * e / p;
        double f0 = arg > 1e-15 ? 0.5 * sqrt(pi) * erf(sqrt(arg)) / sqrt(arg) : 1.;
        if (fabs(fac * norm * f0) <= PRIM_SCREEN_THRESH) continue;
        for (int r = 0; r < rank; ++r) {
          double u, weight;
          if (A + B == 0) {
            u = 0.;
            weight = arg < 1e-8 ? 1. : f0;
          } else
            Roots<rank>::get(arg, r, u, weight);
          Moments<A, B, 0> h[3];
#pragma unroll
          for (int d = 0; d < 3; ++d)
            h[d].build(center[d] - a.xyz[d] + (c.xyz[d] - center[d]) * u, 0., a.xyz[d] - b.xyz[d], (1. - u) / (2 * p),
                       0., 0.);
          Sum::template add<Slice>(h[0], h[1], h[2], w * fac * weight, v, blockIdx.y);
        }
      }
    }
  for (int j = 0; j < nb; ++j)
    for (int ii = 0; ii < width; ++ii) {
      const int i = Slice ? int(blockIdx.y) : ii;
      const int k = j * width + ii;
      if (sample) {
        double* out = sample + (size_t(id) * nb + j) * na + i;
        out[0] = s[k];
        out[size_t(count) * na * nb] = t[k];
        out[2 * size_t(count) * na * nb] = v[k];
        continue;
      }
      if (pair.a == pair.b && i > j) continue;
      int mu = a.offset + i, nu = b.offset + j;
      int ij = mu + n * nu, ji = nu + n * mu;
      overlap[ij] = overlap[ji] = s[k];
      kinetic[ij] = kinetic[ji] = t[k];
      potential[ij] = potential[ji] = v[k];
    }
}
}  // namespace gpu
}  // namespace bagel
