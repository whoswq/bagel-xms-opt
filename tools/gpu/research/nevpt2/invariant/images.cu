// Four values encode a normal-ordered active string, in order of application.
// Positive creates, negative annihilates, zero pads. Only real CI columns here.
extern "C" __global__ void images(const long long *src, const int *op,
                                   const int *ia, const int *ib, const double *ci,
                                   const int a, const int ns, const int nd, const int nb,
                                   const int m, const long long total, double *out) {
    for (long long i = (long long)blockIdx.x*blockDim.x+threadIdx.x;
         i < total; i += (long long)blockDim.x*gridDim.x) {
        const int k = i / ns;
        const int d = i % ns;
        unsigned long long bits = src[d];
        int phase = 0;
        bool ok = true;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int x = op[4*k+j];
            if (!x) break;
            const int pos = (x > 0 ? x : -x)-1;
            const unsigned long long mask = 1ull << (pos < a ? a+pos : pos-a);
            if (((bits & mask) != 0) == (x > 0)) { ok = false; break; }
            // The alpha index is more significant in the determinant address,
            // but alpha comes before beta in the fermionic phase convention.
            const unsigned long long lower = pos < a
                ? (bits >> a) & ((1ull << pos)-1)
                : bits & ((~0ull << a) | (mask-1));
            phase ^= __popcll(lower);
            bits ^= mask;
        }
        if (!ok) continue;
        const int u = ia[bits >> a], v = ib[bits & ((1ull << a)-1)];
        const long long row = (long long)k*nd + u*nb + v;
        // The nonzero mapping of each string is injective.
        for (int j = 0; j < m; ++j)
            out[row*m+j] = (phase & 1) ? -ci[d*m+j] : ci[d*m+j];
    }
}
