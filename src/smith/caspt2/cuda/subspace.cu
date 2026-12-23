// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/smith/caspt2/cuda/subspace.h>
#include <src/smith/caspt2/cuda/device.h>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>
#include <cmath>
#include <cfloat>
#include <math_constants.h>

namespace bagel { namespace gpu {
namespace {
constexpr int threads = 256, max_vectors = 32;
struct Basis {
  double* c[max_vectors];
  double* s[max_vectors];
  double weights[max_vectors];
  int count;
};

// Fixed reductions avoid global atomics and nondeterministic block ordering.
__device__ double block_sum(double x) {
  __shared__ double partial[threads / 32];
  const int lane = threadIdx.x % 32;
  for (int d = 16; d; d /= 2) x += __shfl_down_sync(0xffffffff, x, d);
  if (!lane) partial[threadIdx.x / 32] = x;
  __syncthreads();
  x = threadIdx.x < threads / 32 ? partial[threadIdx.x] : 0.;
  __syncthreads();
  for (int d = 16; d; d /= 2) x += __shfl_down_sync(0xffffffff, x, d);
  return x;
}

// A new column participates in every dot of the same kind. Stream it
// once per four products, retaining the same per-dot summation order.
// Sigma has the extra RHS product, so schedule its stripe first.
constexpr int stripe=4;
template<int N>
__device__ void project_stripe(size_t n, const Basis& basis, const double* grad, double* out,
                               bool sigma, int start) {
  const auto* v = sigma ? basis.s : basis.c;
  const double* x = v[basis.count-1];
  const double* y[N];
  double dot[N]={};
  #pragma unroll
  for (int k=0;k<N;++k) y[k]=start+k==basis.count ? grad : v[start+k];
  for (size_t i=blockIdx.x*threads+threadIdx.x; i<n; i+=gridDim.x*threads) {
    const double xi=x[i];
    #pragma unroll
    for (int k=0;k<N;++k) dot[k]+=xi*y[k][i];
  }
  #pragma unroll
  for (int k=0;k<N;++k) {
    const double value=block_sum(dot[k]);
    const int j=start+k, col=2*j+int(sigma && j!=basis.count);
    if (!threadIdx.x) out[col*gridDim.x+blockIdx.x]=value;
  }
}

__global__ void products(size_t n, Basis basis, const double* grad, double* out) {
  const int start=(blockIdx.y/2)*stripe;
  const bool sigma=blockIdx.y%2==0;
  switch (basis.count+int(sigma)-start) {
    case 1: project_stripe<1>(n,basis,grad,out,sigma,start); break;
    case 2: project_stripe<2>(n,basis,grad,out,sigma,start); break;
    case 3: project_stripe<3>(n,basis,grad,out,sigma,start); break;
    default: project_stripe<stripe>(n,basis,grad,out,sigma,start);
  }
}

__global__ void update(size_t n, Basis basis, const double* grad, const double* d,
                       double shift2, double* c, double* s, double* next, double* out, bool fast) {
  double rr = 0., aa = 0.;
  for (size_t i = blockIdx.x * threads + threadIdx.x; i < n; i += gridDim.x * threads) {
    double x = 0., y = 0.;
    for (int j = 0; j < basis.count; ++j) {
      // Match the separate FP64 products and sums of the host update.
      x = __dadd_rn(x, __dmul_rn(basis.weights[j], basis.c[j][i]));
      y = __dadd_rn(y, __dmul_rn(basis.weights[j], basis.s[j][i]));
    }
    const double r = grad[i] + y, den = __dmul_rn(d[i], d[i]) + shift2;
    // Only round the preconditioner. The vector and stopping norm stay FP64.
    const double inv = fast && den>=FLT_MIN && den<=1./FLT_MIN && fabs(r)<DBL_MAX*FLT_MIN
                     ? double(__frcp_rn(float(den))) : 1./den;
    const double a = -r * inv;
    c[i] = x;
    s[i] = y;
    next[i] = a;
    rr += r*r;
    aa += a*a;
    if (!isfinite(x)) rr = CUDART_INF;
  }
  rr = block_sum(rr);
  aa = block_sum(aa);
  if (!threadIdx.x) {
    out[blockIdx.x] = rr;
    out[blockIdx.x + gridDim.x] = aa;
  }
}

__global__ void reduce(int blocks, const double* in, double* out) {
  double sum = 0.;
  for (int j = threadIdx.x; j < blocks; j += threads) sum += in[blocks*blockIdx.x + j];
  sum = block_sum(sum);
  if (!threadIdx.x) out[blockIdx.x] = sum;
}
} // namespace

// Limit concurrent solves before allocating any of the per-state bases.
// Storage and the A1 operator still check the actual workspace at allocation.
int Caspt2Space::team_limit(size_t rows, int capacity, int planned) noexcept {
  if (planned <= 1 || !rows || capacity < 2 || capacity > max_vectors) return planned;
  size_t available, total;
  if (cudaSetDevice(Caspt2Device::current()) != cudaSuccess ||
      cudaMemGetInfo(&available, &total) != cudaSuccess) return planned;
  const size_t count = MemoryBudget{available, total}.available(0.8) / sizeof(double) / rows / (2*capacity+3);
  return std::max(1, int(std::min<size_t>(planned, count)));
}

struct Caspt2Space::Storage {
  size_t n, bytes;
  int cap, blocks;
  Buffer<> mem;
  Basis basis{};
  double *grad, *denom, *next, *partial, *sums;

  Storage(size_t rows, int capacity, size_t limit) : n(rows), cap(capacity) {
    if (!n || cap < 2 || cap > max_vectors) throw runtime_error("unsupported_dimensions");
    check(cudaSetDevice(Caspt2Device::current()));
    size_t available, total;
    check(cudaMemGetInfo(&available, &total));
    const size_t budget = MemoryBudget{available, total}.available(0.8, limit);
    int dev, sm;
    check(cudaGetDevice(&dev));
    check(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev));
    blocks = std::min<size_t>(sm*16, 1+(n-1)/threads);
    const size_t extra = (2*cap+1)*(blocks+1);
    if (budget/8 <= extra || n > (budget/8-extra)/(2*cap+3)) throw runtime_error("budget");
    mem.resize(n*(2*cap+3)+extra);
    bytes = mem.count*sizeof(double);
    for (int j = 0; j < cap; ++j) {
      basis.c[j] = mem.p + 2*j*n;
      basis.s[j] = mem.p + (2*j+1)*n;
    }
    grad = mem.p + 2*cap*n;
    denom = grad + n;
    next = denom + n;
    partial = next + n;
    sums = partial + blocks*(2*cap+1);
  }

  void bounds(size_t off, size_t len) const {
    if (off > n || len > n - off) throw runtime_error("out_of_bounds");
  }

  vector<double> finish(int cols) {
    check(cudaGetLastError());
    reduce<<<cols,threads>>>(blocks, partial, sums);
    check(cudaGetLastError());
    vector<double> result(cols);
    check(cudaMemcpy(result.data(), sums, cols*sizeof(double), cudaMemcpyDeviceToHost));
    for (double value : result)
      if (!std::isfinite(value)) throw runtime_error("nonfinite");
    return result;
  }
};

Caspt2Space::Caspt2Space(size_t n, int cap, size_t limit) : data_(new Storage(n, cap, limit)) {}
Caspt2Space::~Caspt2Space() = default;
size_t Caspt2Space::bytes() const { return data_->bytes; }

Caspt2Space::Slot Caspt2Space::incoming() {
  auto& a = *data_;
  const int j = a.basis.count == a.cap ? 1 : a.basis.count;
  return {a.grad, a.denom, a.next, a.basis.c[j], a.basis.s[j]};
}

void Caspt2Space::init(size_t off, size_t len, const double* g, const double* d) {
  auto& a = *data_;
  a.bounds(off,len);
  check(cudaMemcpy(a.grad+off, g, len*sizeof(double), cudaMemcpyHostToDevice));
  check(cudaMemcpy(a.denom+off, d, len*sizeof(double), cudaMemcpyHostToDevice));
}

void Caspt2Space::append(size_t off, size_t len, const double* x, const double* s) {
  auto& a = *data_;
  a.bounds(off,len);
  // Entries 1..cap-1 form a ring. Append into the oldest slot on restart.
  const int slot = a.basis.count == a.cap ? 1 : a.basis.count;
  check(cudaMemcpy(a.basis.c[slot]+off, x, len*sizeof(double), cudaMemcpyHostToDevice));
  check(cudaMemcpy(a.basis.s[slot]+off, s, len*sizeof(double), cudaMemcpyHostToDevice));
}

vector<double> Caspt2Space::project(int size) {
  auto& a = *data_;
  auto& b = a.basis;
  if (size != std::min(a.cap, b.count+1)) throw runtime_error("basis_order");
  if (b.count == a.cap) {
    std::rotate(b.c+1, b.c+2, b.c+a.cap);
    std::rotate(b.s+1, b.s+2, b.s+a.cap);
  } else ++b.count;
  const int groups=1+size/stripe+1+(size-1)/stripe;
  products<<<dim3(a.blocks,groups),threads>>>(a.n,b,a.grad,a.partial);
  return a.finish(2*size+1);
}

void Caspt2Space::restart_solution() {
  auto& a = *data_;
  if (!a.basis.count) throw runtime_error("empty_basis");
  check(cudaMemcpyAsync(a.next, a.basis.c[0], a.n*sizeof(double), cudaMemcpyDeviceToDevice));
  a.basis.count = 0;
}

vector<double> Caspt2Space::combine(const double* weights, double shift2) {
  return combine(weights, shift2, false);
}

vector<double> Caspt2Space::combine(const double* weights, double shift2, bool fast) {
  auto& a = *data_;
  if (!a.basis.count || !weights) throw runtime_error("empty_basis");
  std::copy_n(weights, a.basis.count, a.basis.weights);
  update<<<a.blocks,threads>>>(a.n,a.basis,a.grad,a.denom,shift2,a.mem.p,a.mem.p+a.n,a.next,a.partial,fast);
  auto result = a.finish(2);
  for (auto& x : result) x = std::sqrt(x);
  return result;
}

void Caspt2Space::read(size_t off, size_t len, double* c, double* s, double* next) {
  auto& a = *data_;
  a.bounds(off,len);
  if (c) check(cudaMemcpy(c, a.mem.p+off, len*sizeof(double), cudaMemcpyDeviceToHost));
  if (s) check(cudaMemcpy(s, a.mem.p+a.n+off, len*sizeof(double), cudaMemcpyDeviceToHost));
  if (next) check(cudaMemcpy(next, a.next+off, len*sizeof(double), cudaMemcpyDeviceToHost));
}
} }
