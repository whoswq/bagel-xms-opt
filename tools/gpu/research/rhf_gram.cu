// SPDX-License-Identifier: GPL-3.0-or-later
// Check cuBLAS integer products and compare the HF/CASSCF Gram paths.
// Build with the BAGEL source root and GEMMul8 3.5.7 include directories.
#include <cuda_runtime.h>
#include <gemmul8.hpp>
#include <src/util/cuda/runtime.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using bagel::gpu::Buffer;
using bagel::gpu::check;
constexpr int moduli_counts[] = {14, 18, 20};

// A valid INT32 result can lose low bits if a partial sum goes through
// FP32. Test a padded, strided product without any modular arithmetic.
bool exact_int8(cublasHandle_t h) {
  constexpr int m = 208, n = 195, k = 26240, active = k-19, ld = 256, batch = 4;
  constexpr int expected = 127*127*active;
  static_assert(expected > (1 << 24) && expected % 2 == 1);
  Buffer<signed char> x(size_t(ld)*k*batch);
  Buffer<int> out(size_t(ld)*n*batch);
  check(cudaMemset(x.p, 0, x.count));
  check(cudaMemset2D(x.p, k, 127, active, ld*batch));
  check(cudaMemset(out.p, 0, out.count*sizeof(int)));
  const int one = 1, zero = 0;
  check(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
      &one, x.p, CUDA_R_8I, k, ld*k, x.p, CUDA_R_8I, k, ld*k,
      &zero, out.p, CUDA_R_32I, ld, ld*n, batch, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
  std::vector<int> host(out.count);
  out.download(host.data(), out.count);
  int bad=0, first=expected;
  for (int j=0; j<n*batch; ++j)
    for (int i=0; i<m; ++i)
      if (host[j*ld+i] != expected) {
        if (!bad) first = host[j*ld+i];
        ++bad;
      }
  std::printf("int8_gemm m=%d n=%d k=%d batch=%d expected=%d observed=%d mismatches=%d\n",
              m, n, k, batch, expected, first, bad);
  return !bad;
}

// Two Ozaki products can agree on a wrong answer. Compare the entire
// lower triangle of a short final block to its exact integer value.
bool exact_gram(cublasHandle_t h, int moduli) {
  constexpr int n = 195, k = 26222;
  Buffer<> half(size_t(n)*k), out(n*n);
  std::vector<double> host(half.count, 1.);
  half.upload(host);
  check(cudaMemset(out.p, 0, out.count*sizeof(double)));
  const double one = 1., zero = 0.;
  auto run = [&](void* scratch) {
    return gemmul8::syrk<double>(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n, k,
                                 &one, half.p, k, &zero, out.p, n, moduli, true, scratch);
  };
  Buffer<unsigned char> work(run(nullptr).at(0));
  run(work.p);
  check(cudaGetLastError());
  out.download(host.data(), out.count);
  int bad=0;
  double first=k;
  for (int j=0; j<n; ++j)
    for (int i=j; i<n; ++i)
      if (host[j*n+i] != k) {
        if (!bad) first = host[j*n+i];
        ++bad;
      }
  std::printf("ozaki_syrk n=%d k=%d moduli=%d expected=%d observed=%.17g mismatches=%d\n",
              n, k, moduli, k, first, bad);
  return !bad;
}

__global__ void fill(double* a, int count) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const unsigned x = (i ^ (i >> 16)) * 2654435761u;
  a[i] = ldexp((int(x >> 1) - 1073741824) * 0x1p-30, int(x & 15) - 6);
}

// The small-panel path reuses GEMM. The Fock assembly reads the lower
// triangle and reflects it. Test every entry of the resulting operator.
void small_panel(cublasHandle_t h, int n, int k, int moduli) {
  Buffer<> half(n*k), ref(n*n), out(n*n);
  fill<<<(n*k+255)/256,256>>>(half.p, n*k);
  check(cudaGetLastError());
  const double zero = 0.;
  for (double scale : {.5, 1.}) {
    auto triangular = [&](void* scratch) {
      return gemmul8::syrk<double>(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n, k, &scale,
                                   half.p, k, &zero, ref.p, n, moduli, true, scratch);
    };
    auto full = [&](void* scratch) {
      return gemmul8::gemm<double>(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, k, &scale, half.p,
                                   k, half.p, k, &zero, out.p, n, moduli, true, scratch);
    };
    Buffer<unsigned char> work(std::max(triangular(nullptr).at(0), full(nullptr).at(0)));
    triangular(work.p);
    full(work.p);
    check(cudaGetLastError());
    std::vector<double> a(ref.count), b(out.count);
    ref.download(a.data(), a.size());
    out.download(b.data(), b.size());
    double aa=0., bb=0., dd=0.;
    for (int j=0; j<n; ++j)
      for (int i=0; i<n; ++i) {
        const int offset=std::max(i,j)+std::min(i,j)*n;
        const double x=a[offset], y=b[offset];
        aa+=x*x;
        bb+=y*y;
        dd+=(x-y)*(x-y);
      }
    const double error=std::sqrt(dd), rel=1.e-12*std::sqrt(std::max(aa,bb));
    const bool ok=std::isfinite(error) && std::isfinite(rel) && error<=std::max(1.e-12,rel);
    std::printf("n=%d k=%d moduli=%d scale=%g norm_error=%.8g abs_fallback=%d failed=%d\n",
                n,k,moduli,scale,error,ok && error>rel,!ok);
    if (!ok) throw std::runtime_error("small Gram mismatch");
  }
}
}  // namespace

int main() try {
  bagel::gpu::Blas blas;
  check(cublasCreate(&blas.h));
  const auto h = blas.h;
  int version = 0;
  check(cublasGetVersion(h, &version));
  std::printf("cublas_version=%d\n", version);
  bool ok = exact_int8(h);
  // Keep reporting each modulus even when the direct integer check fails.
  for (int moduli : moduli_counts) ok &= exact_gram(h, moduli);
  if (!ok) return 1;
  for (int moduli : moduli_counts) {
    small_panel(h,58,139*5,moduli);
    small_panel(h,58,139*7,moduli);
    small_panel(h,114,558*21,moduli);
    small_panel(h,114,558*36,moduli);
    small_panel(h,128,65536,moduli);
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "Gram check failed: %s\n", e.what());
  return 1;
}
