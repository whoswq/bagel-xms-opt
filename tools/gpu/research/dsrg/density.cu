// SPDX-License-Identifier: GPL-3.0-or-later
// E_pq C is stored as D[CSF, root, ordered pair]. Gather dense matrices
// only on rows where the middle spin-free generator has a contribution.
extern "C" __global__ void dsrg_gather(
    const int* ptr, const int* col, const double* val, const double* d,
    const int* rows, const int* offsets, const int* mid, double* x, double* y,
    int n, int m, int k, int begin, int first, int h, int off, int count) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int width = k-off;
    if (index >= (long long)count*h*m*width) return;
    const long long sample = index/width;
    const int pair = off + index%width;
    const int root = sample%m;
    const int j = begin + sample/(m*h);
    const int slot = offsets[j] + first + (sample/m)%h;
    double left = 0., right = 0.;
    if (slot < offsets[j+1]) {
        const int row = rows[slot];
        const int r = mid[j]*n+row;
        left = d[((long long)row*m+root)*k+pair];
        for (int t = ptr[r]; t < ptr[r+1]; ++t) {
            const long long index_d = ((long long)col[t]*m+root)*k+pair;
            right = fma(val[t], d[index_d], right);
        }
    }
    x[index] = left;
    y[index] = right;
}

// Recover the unique ordered representative, remove the contractions
// implied by its E_pq E_rs E_tu order and write the requested permutation.
extern "C" __global__ void dsrg_complete(
    const double* cube, const double* g1, const double* g2, const int* pos,
    const int* rank, const int* mid, double* out, int a) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const int k = a*a;
    if (i >= k*k*k) return;
    int x = i/(k*k), y = (i/k)%k, z = i%k;
    if (rank[x] < rank[y]) { const int b = x; x = y; y = b; }
    if (rank[z] < rank[y]) { const int b = z; z = y; y = b; }
    const int j = rank[y];
    if (mid[j] != y) {
        x = x%a*a + x/a;
        y = y%a*a + y/a;
        z = z%a*a + z/a;
    }
    const int p = x/a, q = x%a, r = y/a, s = y%a, t = z/a, u = z%a;
    double v = cube[(j*k+pos[q*a+p])*k+pos[z]];
    if (q == r) v -= g2[(p*a+s)*k+z];
    if (q == t) v -= g2[(p*a+u)*k+y];
    if (s == t) v -= g2[x*k+r*a+u];
    if (q == r && s == t) v -= g1[p*a+u];
    out[i] = v;
}

// Apply E_i to the chosen E_j C rows without building or transposing the
// full ordered product. Roots remain contiguous inside a CSF group.
extern "C" __global__ void dsrg_ordered_pairs(
    const int* ptr, const int* col, const double* val, const double* y,
    const int* lhs, const int* rhs, double* out, int n, int m, int count) {
    const long long t = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= (long long)count*n*m) return;
    const int j = t/m/n;
    const int r = lhs[j]*n + t/m%n;
    const long long base = (long long)rhs[j]*n*m+t%m;
    double v = 0.;
    for (int s=ptr[r]; s<ptr[r+1]; ++s)
        v = fma(val[s], y[base+(long long)col[s]*m], v);
    out[t] = v;
}

// M_k(R) = sum_lm (Rk|lm) E_lm C was formed in a GEMM. Contract
// sum_k (E_ik + E_ki) M_k in the same graph used for H and the RDMs.
extern "C" __global__ void dsrg_symmetric_images(
    const int* ptr, const int* col, const double* val, const double* x,
    double* out, int a, int n, int width) {
    const long long t = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= (long long)a*n*width) return;
    const int i = t/width/n, r = (t/width)%n, j = t%width;
    double v = 0.;
    for (int k=0; k<a; ++k) {
        #pragma unroll
        for (int l=0; l<2; ++l) {
            const int p = (l ? k*a+i : i*a+k)*n+r;
            for (int s=ptr[p]; s<ptr[p+1]; ++s)
                v = fma(val[s], x[((long long)k*n+col[s])*width+j], v);
        }
    }
    out[t] = v;
}
