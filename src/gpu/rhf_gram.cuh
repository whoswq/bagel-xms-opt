// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Real fast INT8 SYRK, called only from the closed-shell DF pipeline.
// Include after packed_encode.cuh, outside namespace bagel::gpu.
#if defined(BAGEL_GEMMUL8_PACKED) && __has_include(<../src/oz2/mod/crt_group.hpp>) && \
    __has_include(<../src/oz2/undo_scaling/rescale.hpp>) && \
    __has_include(<../src/oz2/scaling/fast/scaling_fast_declaration.hpp>)
#include "cas_fast_encode.cuh"
#include <../src/oz2/mod/crt_group.hpp>
#include <../src/oz2/undo_scaling/rescale.hpp>
#include <../src/oz2/scaling/fast/scaling_fast_declaration.hpp>
#include <stdexcept>

namespace bagel::gpu::rhf_gram {
namespace gm = gemmul8;
constexpr auto i8 = gm::Backend::INT8;
constexpr unsigned mods = 12;
using Plan = gm::common::crt_group_plan<i8, mods, false>;
using Tree = gm::undo_scaling::crt::node<Plan, 0, Plan::count>;

// H has a different scale for every (P, mu, i). The Gram product needs
// one scale per mu. Retain a row in registers through the norm reduction,
// then encode it without a second global read. Preserve GEMMul8's order
// of 256 independent sums and its rounding, even for a short last panel.
template <int Chunks>
__global__ void encode_half(const double* __restrict__ h, unsigned k, unsigned pitch,
                            char4* __restrict__ dst, size_t plane, int16_t* __restrict__ shifts) {
  static_assert(gm::scaling::fast::threads_fast == 256);
  const unsigned t = threadIdx.x;
  h += size_t(blockIdx.x) * k;
  double values[Chunks][4], sum = 0.;
  __shared__ double partial[32], tile[4][256];
#pragma unroll
  for (int i = 0; i < Chunks; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned r = (i * 4 + j) * 256 + t;
      values[i][j] = r < k ? h[r] : 0.;
      sum = gm::common::Tsqr_add_ru<double>(values[i][j], sum);
    }
  }
  sum = gm::scaling::fast::reduction_nrm(sum, partial);
  const int shift = gm::scaling::fast::calc_sft<i8, mods, double>(sum);
  if (!t) shifts[blockIdx.x] = -shift;
  dst += size_t(blockIdx.x) * (pitch / 4);
#pragma unroll
  for (int i = 0; i < Chunks; ++i) {
    // Regroup four strided loads per thread into one contiguous char4.
    // XOR bits 4 and 5 into the low bits to spread reads across banks.
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) tile[j][t ^ ((t >> 4) & 3)] = values[i][j];
    __syncthreads();
    const unsigned r = i * 256 + t;
    if (r < pitch / 4) {
      auto x = [&](int j) {
        return oz2::cas13::scaled(tile[t / 64][4 * (t % 64) + (j ^ ((t >> 2) & 3))], shift);
      };
      oz2::cas13::store<0, mods>(dst + r, plane / 4, x(0), x(1), x(2), x(3));
    }
  }
}

// Feed all three groups directly from INT32 dot products to the exact
// library CRT tree. Only lower triangle entries are read and committed.
struct Products {
  static constexpr bool complex = false;
  const int32_t* ptr;
  unsigned index, stride;
  template <unsigned I> __device__ __forceinline__ uint2 load() const {
    constexpr unsigned first = Plan::groups.first[I], end = Plan::groups.first[I + 1];
    const gm::mod::crt_group_input<i8, mods, false, first, end>
        in{ptr + size_t(first) * stride, index, stride};
    return {gm::mod::crt_group_value<i8, mods, false, first, end>(in), 0};
  }
};

// Schedule all full lower-triangle tiles in a single batched GEMM. Put
// the short edge first so one more GEMM covers its full cross product.
// The small pointer table resides in the existing SYRK scratch area.
constexpr int tile = 256;
__global__ void panels(const int8_t* code, int32_t* dots, const void** a, const void** b,
                       void** c, int fringe, int pitch, int ld, int blocks) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= mods * blocks) return;
  const int mod = t / blocks;
  int i = 0, j = t % blocks;
  while (j > i) {
    ++i;
    j -= i;
  }
  const int row = fringe + i * tile, col = fringe + j * tile;
  a[t] = code + size_t(mod * ld + row) * pitch;
  b[t] = code + size_t(mod * ld + col) * pitch;
  c[t] = dots + size_t(mod * ld + col) * ld + row;
}

__global__ void restore(const int32_t* __restrict__ dots, const int16_t* __restrict__ shifts,
                        double* __restrict__ out, unsigned n, unsigned ld, unsigned fringe,
                        double alpha, bool add) {
  const unsigned row = blockIdx.x * 32 + threadIdx.x;
  const unsigned col = blockIdx.y * 8 + threadIdx.y;
  if (row >= n || col >= n) return;
  // The short edge occupies the top rows of the product. Transpose its
  // rectangular part when writing the result. Keep its diagonal lower.
  const bool transpose = row < fringe && col >= fringe;
  if (!transpose && (row < col || (col < fringe && row >= fringe))) return;
  const Products raw{dots, col * ld + row, ld * ld};
  const auto v = Tree::reconstruct(raw);
  constexpr auto modulus = Tree::modulus;
  const double x = gm::undo_scaling::crt::centered_double(v.re, modulus);
  const double y = gm::undo_scaling::rescale_crt<double>(x, int(shifts[row]) + int(shifts[col]));
  const unsigned i = transpose ? row * n + col : col * n + row;
  out[i] = add ? gm::common::Taxpby<double, double, double>(alpha, y, 1., out[i]) : alpha * y;
}

inline bool supported(cublasStatus_t status) {
  if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_INVALID_VALUE) return false;
  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("RHF INT8 Gram failed");
  return true;
}

// Submitting either product only touches scratch. When a layout or
// shape is unavailable, the caller may safely retry the library SYRK.
inline bool run(cublasHandle_t h, int n, int k, const double* half, double* out, double alpha,
                bool add, void* work, size_t bytes) {
  // One unsegmented INT8 dot fits INT32 for all supported pitches.
  if (n < 2 * tile || n > 4096 || k < 1024 || k > 65536 || !work) return false;
  const int pitch = (k + 63) / 64 * 64;
  const int ld = (n + 15) / 16 * 16;
  const int fringe = ld % tile, levels = ld / tile;
  const int blocks = levels * (levels + 1) / 2, count = mods * blocks;
  const size_t plane = size_t(ld) * pitch, stride = size_t(ld) * ld;
  const size_t begin = gm::common::padding(plane * mods + n * sizeof(int16_t));
  const size_t pointers = begin + stride * mods * sizeof(int32_t);
  if (bytes < pointers + 3 * count * sizeof(void*)) return false;
  cudaStream_t stream;
  cublasPointerMode_t mode;
  if (cublasGetStream(h, &stream) != CUBLAS_STATUS_SUCCESS ||
      cublasGetPointerMode(h, &mode) != CUBLAS_STATUS_SUCCESS || mode != CUBLAS_POINTER_MODE_HOST)
    return false;

  auto code = static_cast<int8_t*>(work);
  auto shifts = reinterpret_cast<int16_t*>(code + plane * mods);
  auto dots = reinterpret_cast<int32_t*>(code + begin);
  auto a = reinterpret_cast<const void**>(code + pointers);
  auto b = a + count;
  auto c = reinterpret_cast<void**>(code + pointers + 2 * count * sizeof(void*));
  auto packed = reinterpret_cast<char4*>(code);
  if (k <= 4096)
    encode_half<4><<<n, 256, 0, stream>>>(half, k, pitch, packed, plane, shifts);
  else if (k <= 8192)
    encode_half<8><<<n, 256, 0, stream>>>(half, k, pitch, packed, plane, shifts);
  else if (k <= 12288)
    encode_half<12><<<n, 256, 0, stream>>>(half, k, pitch, packed, plane, shifts);
  else if (k <= 16384)
    encode_half<16><<<n, 256, 0, stream>>>(half, k, pitch, packed, plane, shifts);
  else {
    gm::common::matptr_t<int8_t, false> encoded{code};
    gm::scaling::fast::scaling<double, i8, mods>(
        stream, CUBLAS_OP_T, CUBLAS_SIDE_LEFT, n, k, half, k, encoded, pitch, plane, shifts);
  }
  if (ld != n) {
    const auto err = cudaMemset2DAsync(code + size_t(n) * pitch, plane, 0, size_t(ld - n) * pitch, mods, stream);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  }
  panels<<<(count + 127) / 128, 128, 0, stream>>>(code, dots, a, b, c, fringe, pitch, ld, blocks);
  constexpr int one = 1, zero = 0;
  if (fringe && !supported(cublasGemmStridedBatchedEx(
                    h, CUBLAS_OP_T, CUBLAS_OP_N, fringe, ld, pitch, &one,
                    code, CUDA_R_8I, pitch, plane, code, CUDA_R_8I, pitch, plane, &zero,
                    dots, CUDA_R_32I, ld, stride, mods, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT)))
    return false;
  if (!supported(cublasGemmBatchedEx(
          h, CUBLAS_OP_T, CUBLAS_OP_N, tile, tile, pitch, &one, a, CUDA_R_8I, pitch,
          b, CUDA_R_8I, pitch, &zero, c, CUDA_R_32I, ld, count, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT)))
    return false;
  restore<<<dim3((n+31)/32, (n+7)/8), dim3(32, 8), 0, stream>>>(
      dots, shifts, out, n, ld, fringe, alpha, add);
  const auto err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  return true;
}
}  // namespace bagel::gpu::rhf_gram
#else
namespace bagel::gpu::rhf_gram {
inline bool run(cublasHandle_t, int, int, const double*, double*, double, bool, void*, size_t) {
  return false;
}
}  // namespace bagel::gpu::rhf_gram
#endif
