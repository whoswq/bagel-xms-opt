// SPDX-License-Identifier: GPL-3.0-or-later
// Device-only GEMMul8 timing controls for the TPE DF-RHF pipeline.
#include <cuda_runtime.h>
#include <gemmul8.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Buffer {
  double* p = nullptr;
  explicit Buffer(size_t bytes) { check(cudaMalloc(&p, bytes)); }
  ~Buffer() { cudaFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

// Dyadic inputs keep the two sample dot products exactly representable.
__host__ __device__ double value(unsigned i) {
  const unsigned x = (i ^ (i >> 16)) * 2654435761u;
  return (int(x >> 16) - 32768) * 0x1p-15;
}

__global__ void fill(double* a, unsigned count, unsigned seed) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) a[i] = value(i + seed);
}

__global__ void stream_copy(const uint4* __restrict__ a, uint4* __restrict__ b) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  b[i] = a[i];
}

template <class F>
float median_ms(F op, int repeats) {
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  op();
  op();
  std::array<float, 7> samples;
  for (float& ms : samples) {
    check(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i) op();
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    check(cudaEventElapsedTime(&ms, start, stop));
    ms /= repeats;
  }
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(stop));
  std::sort(samples.begin(), samples.end());
  return samples[samples.size()/2];
}

void bandwidth() {
  constexpr size_t bytes = size_t(512) << 20;
  Buffer a(bytes), b(bytes);
  fill<<<bytes / sizeof(double) / 256, 256>>>(a.p, bytes / sizeof(double), 1);
  auto copy = [&] {
    stream_copy<<<bytes / sizeof(uint4) / 256, 256>>>(reinterpret_cast<const uint4*>(a.p),
                                                     reinterpret_cast<uint4*>(b.p));
  };
  const float ms = median_ms(copy, 32);
  std::printf("copy_read_plus_write_GB_s=%.2f\n", 2.0 * bytes / (ms * 1.e6));
}

void gemm(cublasHandle_t handle, int m, int n, int k) {
  const double one = 1., zero = 0.;
  Buffer a(size_t(m)*k*8), b(size_t(n)*k*8), c(size_t(m)*n*8);
  fill<<<(m*k+255)/256, 256>>>(a.p, m*k, 1);
  fill<<<(n*k+255)/256, 256>>>(b.p, n*k, 71);
  // Use the same leading dimensions, orientation and A reuse flags as RHF.
  auto run = [&](void* work, void* saved, bool reuse) {
    return gemmul8::gemm<double>(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one,
                                 a.p, k, b.p, k, &zero, c.p, m, 12, true,
                                 work, saved, nullptr, true, false, reuse, false);
  };
  const auto sizes = run(nullptr, nullptr, false);
  Buffer work(size_t(sizes.at(0))), saved(size_t(sizes.at(1)));
  const double flops = 2. * m * n * k;
  for (bool reuse : {false, true}) {
    // The preceding fresh run populates saved before the reuse measurements.
    const float ms = median_ms([&] { run(work.p, saved.p, reuse); }, flops < 1.e11 ? 5 : 1);
    for (int row : {0, m-1}) {
      const int col = row ? n-1 : 0;
      double actual, expected = 0;
      check(cudaMemcpy(&actual, c.p + col*m + row, sizeof(double), cudaMemcpyDeviceToHost));
      for (int t = 0; t < k; ++t) expected += value(row*k+t+1) * value(col*k+t+71);
      if (actual != expected) throw std::runtime_error("GEMM sample check failed");
    }
    std::printf("m=%d n=%d k=%d reuse_A=%d ms=%.4f TFLOP_s=%.3f\n",
                m, n, k, int(reuse), ms, flops/(ms*1.e9));
  }
}
}  // namespace

int main() {
  cublasHandle_t handle;
  if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return 1;
  bandwidth();
  for (int n : {88, 128, 256}) gemm(handle, 160*778, n, 778);
  for (int n : {4096, 8192}) gemm(handle, n, n, n);
  return cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS ? 0 : 1;
}
