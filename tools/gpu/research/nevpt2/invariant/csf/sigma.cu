// SPDX-License-Identifier: GPL-3.0-or-later
// Short GUGA rows. The column index of a panel varies fastest.
extern "C" __global__ void expand_guga(const int* ptr, const int* col,
    const double* val, const double* x, double* out, int rows, int width) {
    long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (long long)rows * width) return;
    int row = k / width, lane = k % width;
    double v = 0;
    for (int t = ptr[row]; t < ptr[row+1]; ++t)
        v = fma(val[t], x[(long long)col[t]*width + lane], v);
    out[k] = v;
}

// Sum E_pq [h'_pq x + 1/2 sum_rs (pq|rs) E_rs x] without atomic additions.
extern "C" __global__ void reduce_guga(const int* ptr, const int* col,
    const double* val, const double* x, const double* h, const double* panel,
    double* out, int d, int width, int pairs, double shift, const int* lookup) {
    long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (long long)d * width) return;
    int row = k / width, lane = k % width;
    double v = -shift*x[k];
    for (int a=0; a<pairs; ++a) {
        int r = a*d + row;
        for (int t=ptr[r]; t<ptr[r+1]; ++t) {
            long long j = (long long)col[t]*width + lane;
            v = fma(val[t], fma(h[a],x[j],panel[(long long)lookup[a]*d*width+j]), v);
        }
    }
    out[k] = v;
}

// In a real, pair-symmetric Coulomb block E_pq + E_qp is a single column
// of the contraction. Keep all ordered rows for non-symmetric source terms.
extern "C" __global__ void expand_pairs(const int* ptr, const int* col,
    const double* val, const double* x, double* out, int d, int width,
    const int* pairs, int count) {
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (long long)d * count * width) return;
    const int row = k / width, lane = k % width;
    const int j = row / d, r = row % d;
    double v = 0.;
    for (int side = 0; side < 2; ++side) {
        const int a = pairs[2*j+side];
        if (a < 0) break;
        const int index = a*d+r;
        for (int t=ptr[index]; t<ptr[index+1]; ++t)
            v = fma(val[t],x[(long long)col[t]*width+lane],v);
    }
    out[k] = v;
}
