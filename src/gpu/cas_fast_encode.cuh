// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Include after packed_encode.cuh, outside namespace bagel::gpu.
#ifdef BAGEL_GEMMUL8_PACKED
namespace bagel::gpu::oz2 {
namespace cas13 {
using Mant = gm::common::mant_t;

// The 13-modulus row scale limits |2^shift x| to less than 2^51.
// Only a right shift is needed. Saturate the count even for zero and
// tiny inputs. A subnormal's missing leading bit cannot reach the units
// position under a shift obtained from the FP64 squared row norm.
__device__ __forceinline__ Mant scaled(double x, int shift) {
  static_assert(gm::common::table::log2P<i8, 13, false> < 51.f);
  const auto bits = static_cast<unsigned long long>(__double_as_longlong(x));
  const unsigned exp = unsigned(bits >> 52) & 2047u;
  const auto sig = (bits & ((1ull << 52) - 1)) | (1ull << 52);
  const auto mag = sig >> min(63u, 1075u - unsigned(shift) - exp);
  return Mant((bits >> 63) ? -int64_t(mag) : int64_t(mag));
}

// For the nonnegative DP4A sum a, form the low word of a*round(2^32/p)
// plus a quarter-unit bias. After multiplying back by p, the bias
// including reciprocal error is strictly between 0 and 1/2. Since
// p is odd, signed wrapping selects the centered representative;
// the signed high product floors away the bias without a correction.
template<unsigned I, bool FoldBias=false>
__host__ __device__ __forceinline__ int centered(unsigned a) {
  using D = gm::mod::int8_dot_traits<I, false>;
  constexpr unsigned p = D::p;
  constexpr auto unit = 1ull << 32;
  constexpr unsigned inv = unsigned((unit + p / 2) / p);
  static_assert((p & 1) && (D::biased_mant64_max + 2) * p < unit / 4);
  // The high digit sign flip adds a constant mod p. Incorporate its
  // correction into the reciprocal bias so both DP4As start without it.
  constexpr unsigned bias = inv / 4 + (FoldBias ? D::bias_corr64 * inv : 0u);
  const int32_t fraction = int32_t(a * inv + bias);
#ifdef __CUDA_ARCH__
  return __mulhi(fraction, int(p));
#else
  return int((int64_t(fraction) * int(p)) >> 32);
#endif
}

template<unsigned I>
__device__ __forceinline__ signed char residue(Mant x) {
  using D = gm::mod::int8_dot_traits<I, false>;
  if constexpr (I == 0) {
    static_assert(D::p == 256);
    return static_cast<signed char>(x.lo);
  } else {
    // Two unsigned DP4As evaluate the eight base-256 digits modulo p.
    const unsigned hi = gm::mod::dot4_u8(unsigned(x.hi)^0x80000000u,D::weight_hi,0u);
    const unsigned a = gm::mod::dot4_u8(x.lo,D::weight_lo,hi);
    return static_cast<signed char>(centered<I,true>(a));
  }
}

template<unsigned I = 0, unsigned Mods = 13>
__device__ __forceinline__ void store(char4* dst, size_t plane, Mant x, Mant y, Mant z, Mant w) {
  *dst = make_char4(residue<I>(x), residue<I>(y), residue<I>(z), residue<I>(w));
  if constexpr (I + 1 < Mods) store<I + 1, Mods>(dst + plane, plane, x, y, z, w);
}

// Threads produce aligned char4 stores. Two adjacent rows share a
// block. The final strip may be shorter than one warp.
static __global__ void encode(const double* __restrict__ values, int stride, int n, int pitch4,
                              size_t plane4, char4* __restrict__ out, int16_t* __restrict__ shifts,
                              const int16_t* __restrict__ saved) {
  const int row = blockDim.y * blockIdx.y + threadIdx.y;
  if (row >= n) return;
  const int col = blockIdx.z * n + row;
  const int j = blockDim.x * blockIdx.x + threadIdx.x;
  if (j>=pitch4) return;
  const int shift = -saved[col];
  if (!j) shifts[col] = -shift;
  const double* src = values + size_t(blockIdx.z) * stride;
  Mant a[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int k = j * 4 + t;
    const int hi = max(row, k);
    const int idx = hi * (hi + 1) / 2 + min(row, k);
    a[t] = k < n ? scaled(src[idx], shift) : Mant{};
  }
  store(out + size_t(col) * pitch4 + j, plane4, a[0], a[1], a[2], a[3]);
}
} // namespace cas13

// Same workspace as encode(..., ld, 13, ...). Keep the original reduction
// and rounding order when populating the immutable per-row shift cache.
inline void fast_encode13(const double* values, int stride, const int* map, int n, int m, int ld,
                          void* buffer, int16_t* saved, bool ready) {
  if (!ready || ld % 32 || m % n || m / n > 65535) {
    encode(values, stride, map, n, m, ld, 13, buffer, saved, ready);
    return;
  }
  const size_t plane4 = gm::common::padding(m) * (ld / 4);
  auto out = static_cast<char4*>(buffer);
  auto shifts = reinterpret_cast<int16_t*>(out + 13 * plane4);
  cas13::encode<<<dim3((ld+511)/512, (n+1)/2, m/n), dim3(128,2)>>>(
      values, stride, n, ld / 4, plane4, out, shifts, saved);
}
} // namespace bagel::gpu::oz2
#endif
