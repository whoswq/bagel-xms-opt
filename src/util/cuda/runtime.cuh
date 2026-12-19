// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace bagel {
namespace gpu {
using std::runtime_error;
using std::vector;
using Clock = std::chrono::steady_clock;
inline void check(cudaError_t e) {
  if (e != cudaSuccess) throw runtime_error(std::string("CUDA: ") + cudaGetErrorString(e));
}
inline void check(cublasStatus_t e) {
  if (e != CUBLAS_STATUS_SUCCESS) throw runtime_error("cuBLAS status " + std::to_string(int(e)));
}
struct Blas {
  cublasHandle_t h{};
  Blas() = default;
  Blas(const Blas&) = delete;
  Blas& operator=(const Blas&) = delete;
  ~Blas() {
    if (h) cublasDestroy(h);
  }
};

// The single-rank RHF driver owns all device buffers on the calling thread.
// Excludes the runtime context and cuBLAS internal allocations.
struct Traffic {
  size_t live = 0, peak = 0, h2d = 0, d2h = 0;
};
inline Traffic& device_traffic() {
  static thread_local Traffic state;
  return state;
}

template <class T = double>
struct Buffer {
  T* p = nullptr;
  size_t count = 0;
  explicit Buffer(size_t n = 0) { resize(n); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    if (p) cudaFree(p);
    device_traffic().live -= count * sizeof(T);
  }
  void clear() {
    if (p) check(cudaFree(p));
    device_traffic().live -= count * sizeof(T);
    p = nullptr;
    count = 0;
  }
  void resize(size_t n) {
    if (n <= count) return;
    if (n > std::numeric_limits<size_t>::max() / sizeof(T)) throw runtime_error("CUDA allocation size overflow");
    clear();
    check(cudaMalloc(&p, n * sizeof(T)));
    count = n;
    device_traffic().live += count * sizeof(T);
    device_traffic().peak = std::max(device_traffic().peak, device_traffic().live);
  }
  void upload(const T* src, size_t n) {
    resize(n);
    check(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
    device_traffic().h2d += n * sizeof(T);
  }
  void upload(const vector<T>& v) { upload(v.data(), v.size()); }
  void download(T* dst, size_t n) const {
    if (n > count) throw runtime_error("CUDA download exceeds buffer size");
    check(cudaMemcpy(dst, p, n * sizeof(T), cudaMemcpyDeviceToHost));
    device_traffic().d2h += n * sizeof(T);
  }
};
}  // namespace gpu
}  // namespace bagel
