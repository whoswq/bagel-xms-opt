// SPDX-License-Identifier: GPL-3.0-or-later
// Included in bagel::gpu after Buffer and check.
namespace oz2 {
// Transpose packed AO pairs into the upper triangle of every auxiliary plane.
// Both global reads and writes use the contiguous index in their layout.
__global__ void unpack(const double* src, double* dst, int n, int q, int first) {
  __shared__ double tile[32][33];
  int i = blockIdx.x * 32, j = first + blockIdx.y, a = blockIdx.z * 32;
  if (i > j) return;
  int x = threadIdx.x, y = threadIdx.y;
  size_t col = triangle(j) - triangle(first) + i;
  for (int t = y; t < 32; t += 8)
    if (i + t <= j && a + x < q) tile[t][x] = src[(col + t) * q + a + x];
  __syncthreads();
  for (int t = y; t < 32; t += 8)
    if (i + x <= j && a + t < q) dst[(size_t(a + t) * n + j) * n + i + x] = tile[x][t];
}
__global__ void mirror(double* dst, int n) {
  __shared__ double tile[32][33];
  int i = blockIdx.x * 32, j = blockIdx.y * 32;
  if (i > j) return;
  int x = threadIdx.x, y = threadIdx.y;
  dst += size_t(blockIdx.z) * n * n;
  for (int t = y; t < 32; t += 8)
    if (i + x < j + t && j + t < n) tile[t][x] = dst[(j + t) * n + i + x];
  __syncthreads();
  for (int t = y; t < 32; t += 8)
    if (i + t < j + x && j + x < n) dst[(i + t) * n + j + x] = tile[x][t];
}

// L(nu,mu,P) is read directly by both GEMV and transposed GEMM.
// Each thread block transposes an edge-safe 32 by 32 tile of H(mu,P,i).
__global__ void transpose_blocks(const double* src, double* dst, int n, int q, int rows) {
  __shared__ double tile[32][33];
  const int mu = blockIdx.x * 32, p = blockIdx.y * 32, i = blockIdx.z;
  const int x = threadIdx.x, y = threadIdx.y;
  for (int t = y; t < 32; t += 8)
    if (mu + x < n && p + t < rows) tile[t][x] = src[mu + x + n * (p + t + rows * i)];
  __syncthreads();
  for (int t = y; t < 32; t += 8)
    if (mu + t < n && p + x < rows) dst[p + x + size_t(q) * (i + gridDim.z * (mu + t))] = tile[x][t];
}

// Last resort for sensitive dense whiteners when even one encoded column
// exceeds the workspace budget. Recover both the product and sum residuals
// without staging another panel or downgrading to an ordinary FP64 dot.
__global__ void compensated_whiten(int q, const double* a, const double* b, double* c) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= q) return;
  const size_t col = size_t(blockIdx.y) * q;
  double sum = 0., tail = 0.;
  for (int k = 0; k < q; ++k) {
    const double x = a[row + size_t(k)*q], y = b[col+k];
    const double p = __dmul_rn(x, y);
    const double t = __dadd_rn(sum, p), z = t - sum;
    tail += ((sum - (t - z)) + (p - z)) + __fma_rn(x, y, -p);
    sum = t;
  }
  c[col+row] = sum + tail;
}

struct Ops {
  Buffer<unsigned char> work;
  Buffer<> tmp;
  int w = 18, h = 14, k = 14;
  bool fast = true;
  size_t limit = 0;
  const double one = 1., zero = 0.;
  template <class F>
  bool run(F op, bool* saved_a = nullptr) {
    auto bytes = op(nullptr).at(0);
    if (!(bytes > 0. && bytes < 1.e12)) throw runtime_error("Invalid GEMMul8 workspace");
    // Other clients (CI, AH) can reserve storage between two calls.
    // Reusing the existing workspace requires no additional allocation.
    if (limit && size_t(bytes) > work.count && traffic.live - work.count + size_t(bytes) > limit) return false;
    if (saved_a && size_t(bytes) > work.count) *saved_a = false;
    work.resize(size_t(bytes));
    op(work.p);
    check(cudaGetLastError());
    if (saved_a) *saved_a = true;
    return true;
  }
  void whiten(cublasHandle_t handle, bool tri, int q, int cols, const double* a, const double* b, double* c,
              bool* saved_metric = nullptr, bool protect_dense = false) {
    // GEMMul8 keeps A and its exponents at the start of the workspace.
    // Only consecutive calls with the same metric may share this flag.
    // A larger panel can force a reallocation, invalidating the prefix.
    if (tri || !fast) saved_metric = nullptr;
    int tile = 8192;
    for (int j = 0; j < cols;) {
      int nc = std::min(cols - j, tile);
      size_t off = size_t(q) * j;
      if (run([&](void* p) {
            if (tri)
              return gemmul8::trmm<double>(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                           CUBLAS_DIAG_NON_UNIT, q, nc, &one, a, q, b + off, q, c + off, q, w, fast,
                                           p);
            return gemmul8::gemm<double>(handle, CUBLAS_OP_N, CUBLAS_OP_N, q, nc, q, &one, a, q, b + off, q, &zero,
                                         c + off, q, w, fast, p, nullptr, nullptr, saved_metric != nullptr, false,
                                         saved_metric && *saved_metric, false);
          }, saved_metric))
        j += nc;
      else if (!(tile = nc / 2)) {
        // cuBLAS can finish the remaining columns without CRT scratch.
        if (protect_dense && !tri) {
          while (j < cols) {
            const int width = std::min(cols - j, 65535);
            const size_t start = size_t(q) * j;
            compensated_whiten<<<dim3((q+127)/128, width), 128>>>(q, a, b+start, c+start);
            check(cudaGetLastError());
            j += width;
          }
        } else if (tri)
          check(cublasDtrmm(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                           q, cols - j, &one, a, q, b + off, q, c + off, q));
        else
          check(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, q, cols - j, q, &one, a, q, b + off, q,
                           &zero, c + off, q));
        return;
      }
    }
  }
  void transform(cublasHandle_t handle, int q, int n, int occ, const double* b, const double* coeff, double* half) {
    // The contraction label nu is contiguous. Group several auxiliary
    // planes into one GEMM, keeping the same orientation across iterations.
    int block = std::min(q, std::max(1, 131072 / n));
    for (int a = 0; a < q;) {
      int width = std::min(q - a, block), m = n * width;
      if (limit && traffic.live + (std::max(tmp.count, size_t(m) * occ) - tmp.count) * sizeof(double) > limit) {
        if (!(block = width / 2)) throw runtime_error("Insufficient GPU workspace for Ozaki II transform");
        continue;
      }
      tmp.resize(size_t(m) * occ);
      if (!run([&](void* p) {
            return gemmul8::gemm<double>(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, occ, n, &one, b + size_t(a) * n * n, n,
                                         coeff, n, &zero, tmp.p, m, h, fast, p);
          })) {
        if (!(block = width / 2)) throw runtime_error("Insufficient GPU workspace for Ozaki II transform");
        continue;
      }
      transpose_blocks<<<dim3((n + 31) / 32, (width + 31) / 32, occ), dim3(32, 8)>>>(tmp.p, half + a, n, q, width);
      check(cudaGetLastError());
      a += width;
    }
  }
  void gram(cublasHandle_t handle, int n, int dim, const double* a, double* out, double scale,
            bool accumulate = false) {
    // An INT8 inner product fits in INT32 for at most 131071 worst-case terms.
    int tile = 65536;
    for (int r = 0; r < dim;) {
      int rows = std::min(dim - r, tile);
      if (run([&](void* p) {
            return gemmul8::syrk<double>(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n, rows, &scale, a + r, dim,
                                         (r || accumulate) ? &one : &zero, out, n, k, fast, p);
          }))
        r += rows;
      else if (!(tile = rows / 2)) {
        check(cublasDsyrk(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n, dim - r, &scale,
                          a + r, dim, (r || accumulate) ? &one : &zero, out, n));
        return;
      }
    }
  }
};
}  // namespace oz2
