// SPDX-License-Identifier: GPL-3.0-or-later
// Only two columns. Carry the product and addition remainders through
// both applications of the (possibly rectangular) metric factor.
struct Acc {
  double hi, lo;
  __device__ void add(double x, double e) {
    double s = __dadd_rn(hi, x);
    double t = __dsub_rn(s, hi);
    lo += e + (__dsub_rn(hi, __dsub_rn(s, t)) + __dsub_rn(x, t));
    hi = s;
  }
};

extern "C" __global__ void dsrg_charge(const double* w, const double* in, const double* low,
                                       double* out, double* tail, int n, int k, int trans) {
  const int lane = threadIdx.x & 31;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (row >= n) return;
  Acc sum[2] = {};
  for (int j = lane; j < k; j += 32) {
    double a = w[trans ? (long long)j*n+row : (long long)row*k+j];
    #pragma unroll
    for (int col = 0; col < 2; ++col) {
      const double b = in[2*j+col];
      double p = __dmul_rn(a,b);
      double e = __fma_rn(a,b,-p);
      if (trans) e += a * low[2*j+col];
      sum[col].add(p,e);
    }
  }
  #pragma unroll
  for (int col = 0; col < 2; ++col) {
    Acc x = sum[col];
    for (int d = 16; d; d >>= 1) {
      double v = __shfl_down_sync(0xffffffffu,x.hi,d);
      double e = __shfl_down_sync(0xffffffffu,x.lo,d);
      x.add(v,e);
    }
    if (!lane) {
      out[2*row+col] = trans ? x.hi+x.lo : x.hi;
      if (!trans) tail[2*row+col] = x.lo;
    }
  }
}
