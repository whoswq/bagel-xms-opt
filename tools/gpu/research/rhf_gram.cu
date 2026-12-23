// SPDX-License-Identifier: GPL-3.0-or-later
// Compare the small-panel RHF Gram and GEMMul8 SYRK on identical H.
// Build with the BAGEL source root and GEMMul8 3.5.7 include directories.
#include <cuda_runtime.h>
#include <gemmul8.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Array {
  double* p = nullptr;
  explicit Array(size_t count) { check(cudaMalloc(&p, count * sizeof(double))); }
  ~Array() { cudaFree(p); }
  Array(const Array&) = delete;
  Array& operator=(const Array&) = delete;
};

__global__ void fill(double* a, int count) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const unsigned x = (i ^ (i >> 16)) * 2654435761u;
  a[i] = ldexp((int(x >> 1) - 1073741824) * 0x1p-30, int(x & 15) - 6);
}

// The small-panel path reuses GEMM. The Fock assembly reads the lower
// triangle and reflects it. Test every entry of the resulting operator.
void small_panel(cublasHandle_t h, int n, int k, int moduli) {
  Array half(n*k), ref(n*n), out(n*n);
  fill<<<(n*k+255)/256,256>>>(half.p, n*k);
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
    const size_t bytes = std::max(triangular(nullptr).at(0), full(nullptr).at(0));
    Array work((bytes+7)/8);
    triangular(work.p);
    full(work.p);
    std::vector<double> a(n*n), b(n*n);
    check(cudaMemcpy(a.data(), ref.p, a.size()*sizeof(double), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b.data(), out.p, b.size()*sizeof(double), cudaMemcpyDeviceToHost));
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

int main() {
  cublasHandle_t h;
  if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return 1;
  for (int moduli : {14,18,20}) {
    small_panel(h,58,139*5,moduli);
    small_panel(h,58,139*7,moduli);
    small_panel(h,114,558*21,moduli);
    small_panel(h,114,558*36,moduli);
    small_panel(h,128,65536,moduli);
  }
  return cublasDestroy(h) == CUBLAS_STATUS_SUCCESS ? 0 : 1;
}
