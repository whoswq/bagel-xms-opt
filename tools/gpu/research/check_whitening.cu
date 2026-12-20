// SPDX-License-Identifier: GPL-3.0-or-later
// Exercise the actual RHF dense whitening wrapper without a second SCF.
#include <src/util/cuda/runtime.cuh>
#include <gemmul8.hpp>
#include <cstdio>

// The backend also instantiates these kernels. Give the probe its own symbols.
namespace bagel::gpu::sample {
static thread_local Traffic& traffic = device_traffic();
__host__ __device__ inline size_t triangle(int i) { return size_t(i)*(i+1)/2; }
#include <src/gpu/ozaki2.cuh>
}

void gpu_whitening(int q, int cols, const double* m, const double* b, double* out, int moduli) {
  using namespace bagel::gpu;
  Blas blas;
  check(cublasCreate(&blas.h));
  Buffer<> a, x, y(size_t(q)*cols);
  a.upload(m, size_t(q)*q);
  x.upload(b, y.count);
  if (moduli == 0) {
    const double one = 1., zero = 0.;
    check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, q, cols, q, &one,
                      a.p, q, x.p, q, &zero, y.p, q));
  } else {
    sample::oz2::Ops ops;
    if (moduli < 0) ops.limit = device_traffic().live;  // Force compensated fallback.
    else ops.w = moduli;
    bool saved = false;
    // Two panels exercise both first encoding and reuse of the same metric.
    const int width = (cols+1)/2;
    for (int col = 0; col < cols; col += width) {
      const auto start = size_t(q)*col;
      ops.whiten(blas.h, false, q, std::min(width, cols-col), a.p, x.p+start,
                 y.p+start, &saved, true);
      if (saved != (moduli > 0)) throw runtime_error("Unexpected whitening path");
    }
  }
  y.download(out, y.count);
}

// Time an unfiltered panel at the requested shape. The timed region excludes
// uploads, initial workspace allocation, integral generation and layout changes.
void time_whitening(int q, int cols, const double* m, const double* b) {
  using namespace bagel::gpu;
  Blas blas;
  check(cublasCreate(&blas.h));
  Buffer<> a, x, y(size_t(q)*cols);
  a.upload(m, size_t(q)*q);
  x.upload(b, y.count);
  sample::oz2::Ops ops;
  const double one = 1., zero = 0.;
  bool saved = false;
  auto run = [&](int mode) {
    if (mode == 0) {
      check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, q, cols, q, &one,
                        a.p, q, x.p, q, &zero, y.p, q));
    } else {
      if (mode == 1) saved = false;
      ops.whiten(blas.h, false, q, cols, a.p, x.p, y.p, &saved, true);
      if (!saved) throw runtime_error("Expected Ozaki II whitening");
    }
  };
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  for (int i = 0; i < 3; ++i) run(i);
  for (int rep = 0; rep < 9; ++rep) {
    float ms[3];
    for (int i = 0; i < 3; ++i) {
      const int mode = (rep+i)%3;
      check(cudaEventRecord(start));
      run(mode);
      check(cudaEventRecord(stop));
      check(cudaEventSynchronize(stop));
      check(cudaEventElapsedTime(ms+mode, start, stop));
    }
    std::printf("PANEL q=%d cols=%d fp64_ms=%.6f encode_ms=%.6f reuse_ms=%.6f\n",
                q, cols, ms[0], ms[1], ms[2]);
  }
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(stop));
}
