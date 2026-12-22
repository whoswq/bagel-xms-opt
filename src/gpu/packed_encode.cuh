// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Optional adapter for the fast INT8 workspace of GEMMul8 3.5.7. Keep the
// normal public-API path for installs that only ship public headers.
#if GEMMUL8_VERSION_CODE == 30507 && __has_include(<../src/oz2/scaling/fast/calc_sft.hpp>) && \
    __has_include(<../src/oz2/scaling/general/scaling_colwise.hpp>)
#define BAGEL_GEMMUL8_PACKED 1
#include <../src/oz2/scaling/fast/calc_sft.hpp>
#include <../src/oz2/scaling/general/scaling_colwise.hpp>

namespace bagel::gpu::oz2 {
namespace gm = gemmul8;
constexpr auto i8 = gm::Backend::INT8;

// Match the existing colwise norm reduction, rounding and residue layout.
// Keep the expanded AO row in shared memory instead of writing a dense
// FP64 slab and reading it twice (norm, then modular encoding).
template <unsigned Mods>
__global__ void packed_encode(const double* __restrict__ values, int stride, const int* __restrict__ map, int n,
                              int ld, size_t plane, int8_t* encoded, int16_t* shifts, int16_t* saved,
                              int16_t* trial_shifts=nullptr) {
  extern __shared__ double row[];
  __shared__ double partial[32];
  int col = blockIdx.x;
  const double* src = values + size_t(col / n) * stride;
  map += (col % n) * n;
  double sum = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    double x = src[map[i]];
    row[i] = x;
    sum = gm::common::Tsqr_add_ru<double>(x, sum);
  }
  sum = gm::scaling::fast::reduction_nrm(sum, partial);
  int shift = gm::scaling::fast::calc_sft<i8, Mods, double>(sum);
  if (!threadIdx.x) saved[col] = shifts[col] = -shift;
  // The orbital and response moduli differ, but use exactly the same
  // FP64 row norm. Compute both before discarding this reduction.
  if constexpr (Mods==18) {
    if (trial_shifts && !threadIdx.x)
      trial_shifts[col] = -gm::scaling::fast::calc_sft<i8, 13, double>(sum);
  }
  gm::common::matptr_t<int8_t, false> a{encoded};
  gm::scaling::general::scaling_colwise_full_device<double, i8, Mods, false>(n, row, a, ld / 4, plane / 4, shift);
}
// Only 2 bytes per (P,mu) are needed to reuse the row exponent even
// when the complete Ozaki residue panels do not fit. Adjacent threads
// encode four values each, writing a full char4 for every modulus.
template <unsigned Mods, bool Triangle = false>
__global__ void encode_scaled(const double* __restrict__ values, int stride, const int* __restrict__ map, int n,
                              int ld, size_t plane, int8_t* encoded, int16_t* shifts, const int16_t* saved) {
  int col = blockIdx.x;
  int shift = -saved[col];
  if (!threadIdx.x) shifts[col] = -shift;
  const double* src = values + size_t(col / n) * stride;
  const int mu = col % n;
  if constexpr (!Triangle) map += mu * n;
  for (int j = threadIdx.x; j < ld / 4; j += blockDim.x) {
    int base = j * 4;
    double x[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int i = base + t;
      if constexpr (Triangle) {
        // Avoid the dependent load through map for canonical AO pairs.
        const int hi = max(mu, i);
        x[t] = i < n ? src[hi * (hi + 1) / 2 + min(mu, i)] : 0.;
      } else {
        x[t] = i < n ? src[map[i]] : 0.;
      }
    }
    size_t off = size_t(col) * ld / 4 + j;
    gm::scaling::general::scaling_colwise_store4_real<double, i8, Mods, false>(
        reinterpret_cast<char4*>(encoded) + off, plane / 4, 0, x[0], x[1], x[2], x[3], shift);
  }
}
inline int encoding_stride(int n, int m, int mods, size_t bytes, bool allow18=false) {
  // Derive the pitch from the linked library's workspace query. Both
  // standard and reduced contraction padding must match the exact layout.
  if ((mods != 12 && mods != 13 && mods != 14 && !(allow18 && (mods == 18 || mods == 20))) || n > 4096) return 0;
  for (int alignment : {64, 256}) {
    int ld = ((n + alignment - 1) / alignment) * alignment;
    if (gm::common::padding(m) * (size_t(ld) * mods + sizeof(int16_t)) + gm::common::PAD_SIZE - 1 == bytes) return ld;
  }
  return 0;
}
inline void encode(const double* values, int stride, const int* map, int n, int m, int ld, int mods, void* buffer,
                   int16_t* saved, bool ready, int16_t* trial_shifts=nullptr, bool triangle18=false) {
  size_t plane = gm::common::padding(m) * ld;
  auto a = static_cast<int8_t*>(buffer);
  auto shift = reinterpret_cast<int16_t*>(a + plane * mods);
  if (ready) {
    if (mods == 12)
      encode_scaled<12><<<m, 256>>>(values, stride, map, n, ld, plane, a, shift, saved);
    else if (mods == 13)
      encode_scaled<13><<<m, 256>>>(values, stride, map, n, ld, plane, a, shift, saved);
    else if (mods == 14)
      encode_scaled<14><<<m, 256>>>(values, stride, map, n, ld, plane, a, shift, saved);
    else if (mods == 20)
      encode_scaled<20><<<m, 256>>>(values, stride, map, n, ld, plane, a, shift, saved);
    else if (triangle18 && mods == 18 && n <= 4096)
      encode_scaled<18,true><<<m, 256>>>(values, stride, nullptr, n, ld, plane, a, shift, saved);
    else
      encode_scaled<18><<<m, 256>>>(values, stride, map, n, ld, plane, a, shift, saved);
    return;
  }
  if (mods == 12)
    packed_encode<12><<<m, 256, n * 8>>>(values, stride, map, n, ld, plane, a, shift, saved);
  else if (mods == 13)
    packed_encode<13><<<m, 256, n * 8>>>(values, stride, map, n, ld, plane, a, shift, saved);
  else if (mods == 14)
    packed_encode<14><<<m, 256, n * 8>>>(values, stride, map, n, ld, plane, a, shift, saved);
  else if (mods == 20)
    packed_encode<20><<<m, 256, n * 8>>>(values, stride, map, n, ld, plane, a, shift, saved);
  else
    packed_encode<18><<<m, 256, n * 8>>>(values, stride, map, n, ld, plane, a, shift, saved, trial_shifts);
}
}  // namespace bagel::gpu::oz2
#endif
