// SPDX-License-Identifier: GPL-3.0-or-later
// A small C ABI for the same CUDA route used by XMS. The caller owns the
// CuPy arrays and the stream. No BAGEL runtime or Python headers are needed.
#include <src/util/cuda/ozaki.cuh>
#include <cstdio>

#ifndef BAGEL_GEMMUL8
#error "Build this optional adapter with BAGEL_GEMMUL8 and GEMMul8"
#endif

// The ABI functions use Plan* below. Its type needs external linkage so
// those functions stay visible in the dynamic symbol table.
namespace csf_gemm {
using namespace bagel::gpu;
thread_local char message[512];

// A matching address is a hint only. CuPy may update a matrix in place or
// recycle its allocation. Compare every bit, including the signs of zeros.
__global__ void changed(const double* src, const double* saved, size_t n, int* flag) {
  bool different = false;
  for (size_t i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += blockDim.x*gridDim.x)
    different |= __double_as_longlong(src[i]) != __double_as_longlong(saved[i]);
  if (__syncthreads_or(different) && !threadIdx.x) atomicExch(flag, 1);
}

// Keeping the fixed matrix on the cuBLAS left yields (batch, n, m).
// Write (batch, m, n) directly into the caller's destination.
__global__ void unpack(const double* src, double* dst, int m, int n) {
  __shared__ double tile[32][33];
  const int i = blockIdx.x*32, j = blockIdx.y*32;
  const int x = threadIdx.x, y = threadIdx.y;
  const size_t off = size_t(blockIdx.z)*m*n;
  for (int t = y; t < 32; t += 8)
    if (i+x < m && j+t < n) tile[t][x] = src[off + size_t(j+t)*m + i+x];
  __syncthreads();
  for (int t = y; t < 32; t += 8)
    if (i+t < m && j+x < n) dst[off + size_t(i+t)*n + j+x] = tile[x][t];
}

template <class F> int invoke(F run) noexcept {
  try {
    return run();
  } catch (const std::exception& e) {
    std::snprintf(message, sizeof(message), "%s", e.what());
  } catch (...) {
    std::snprintf(message, sizeof(message), "unknown GEMMul8 failure");
  }
  return -1;
}

struct Plan {
  Blas blas;
  ozaki::Route route;
  int version = 0;
  Plan(int moduli, bool adaptive, size_t bytes, cudaStream_t stream)
      : route(adaptive ? 1 : 2, bytes, moduli) {
    check(cublasCreate(&blas.h));
    check(cublasSetStream(blas.h, stream));
    check(cublasGetVersion(blas.h, &version));
  }

  template<bool TransposeB>
  int product(cublasOperation_t op, int m, int n, int k, const double* a,
              const double* b, double* c, bool reuse, size_t requested) {
    const auto before = route.stats.ozaki_calls;
    size_t available = requested;
    if (requested > route.bytes()) {
      size_t free, total;
      check(cudaMemGetInfo(&free, &total));
      // Route releases its old allocation before growing the scratch.
      if (requested - route.bytes() > free) available = 0;
    }
    route.gemm_with_native<TransposeB>(
        blas.h, op, m, n, k, a, b, c, false, reuse, available, [&] {
          const double one = 1., zero = 0.;
          check(cublasDgemm(blas.h, op, TransposeB ? CUBLAS_OP_T : CUBLAS_OP_N,
                            m, n, k, &one, a, op == CUBLAS_OP_N ? m : k,
                            b, TransposeB ? n : k, &zero, c, m));
        });
    return int(route.stats.ozaki_calls != before);
  }
};
}  // namespace csf_gemm

extern "C" {
using csf_gemm::Plan;
using csf_gemm::invoke;
using csf_gemm::message;

const char* csf_gemm_error() { return message; }

int csf_gemm_create(void** out, int moduli, int adaptive, size_t bytes, cudaStream_t stream) {
  return invoke([&] {
    *out = new Plan(moduli, adaptive != 0, bytes, stream);
    return 0;
  });
}

void csf_gemm_destroy(Plan* p) { delete p; }

// saved has room for count doubles plus the change flag. The snapshot is
// owned by the Python plan and never aliases the user's input or scratch.
int csf_gemm_snapshot(Plan* p, const double* src, double* saved, size_t count, int compare) {
  return invoke([&] {
    cudaStream_t stream;
    bagel::gpu::check(cublasGetStream(p->blas.h, &stream));
    if (compare) {
      auto flag = reinterpret_cast<int*>(saved+count);
      bagel::gpu::check(cudaMemsetAsync(flag, 0, sizeof(int), stream));
      csf_gemm::changed<<<1024, 256, 0, stream>>>(src, saved, count, flag);
      bagel::gpu::check(cudaGetLastError());
      int mismatch;
      bagel::gpu::ozaki::detail::read_back(stream, &mismatch, flag, sizeof(int));
      if (!mismatch) return 1;
    }
    bagel::gpu::check(cudaMemcpyAsync(saved, src, count*sizeof(double),
                                      cudaMemcpyDeviceToDevice, stream));
    return 0;
  });
}

int csf_gemm_unpack(Plan* p, const double* src, double* dst, int batches, int m, int n) {
  return invoke([&] {
    cudaStream_t stream;
    bagel::gpu::check(cublasGetStream(p->blas.h, &stream));
    const dim3 grid((m+31)/32, (n+31)/32, batches);
    csf_gemm::unpack<<<grid, dim3(32, 8), 0, stream>>>(src, dst, m, n);
    bagel::gpu::check(cudaGetLastError());
    return 0;
  });
}

int csf_gemm_bytes(int m, int n, int k, int moduli, size_t* bytes) {
  return invoke([&] {
    // Row-major AB is the column-major product B^T A^T. Match the
    // saved-left region, alignment, reduction and FP64 trial in Route.
    const auto work = gemmul8::workSize<false>(n, m, k, moduli, true, false,
                                               nullptr, nullptr, true);
    *bytes = ((work + 255) & ~size_t(255)) + bagel::gpu::ozaki::detail::validation_bytes
             + size_t(m)*n*sizeof(double);
    return 0;
  });
}

int csf_gemm_apply(Plan* p, int m, int n, int k, int fortran_a, int fortran_b,
                   const double* a, const double* b, double* c, int reuse, size_t requested) {
  return invoke([&] {
    const auto op = fortran_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    return fortran_a ? p->product<true>(op, n, m, k, b, a, c, reuse, requested)
                     : p->product<false>(op, n, m, k, b, a, c, reuse, requested);
  });
}

void csf_gemm_stats(Plan* p, size_t* counts, double* errors) {
  const auto& s = p->route.stats;
  counts[0] = s.ozaki_calls;
  counts[1] = s.fp64_calls;
  counts[2] = s.ozaki_probes;
  counts[3] = s.ozaki_rejected;
  counts[4] = s.ozaki_reuse;
  counts[5] = s.ozaki_abs_fallback;
  counts[6] = p->route.bytes();
  counts[7] = p->version;
  errors[0] = s.ozaki_error;
  errors[1] = s.ozaki_ratio;
}
}
