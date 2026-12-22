// FP64 two-state real path. Each row is an (external string, active eigenstate).
// Per-block sums have no inter-block atomics. The final reduction runs in CuPy.
extern "C" __global__ void pair_contract(const double *b, const double *gap,
                                         const double *offset, const int nactive,
                                         const long long n, const double s,
                                         double *out) {
    constexpr int width = 256;
    __shared__ double buf[6][width];
    const int t = threadIdx.x;
    double sum[6] = {};
    for (long long i = blockIdx.x * width + t; i < n; i += gridDim.x * width) {
        const double eps = offset[i / nactive];
        const int k = 2 * (i % nactive);
        double y[2], v[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const double d = gap[k+j] + eps;
            const double x = -s*d*d;
            const double w = exp(x);
            const double a = x > -0.25 ? -expm1(x) : 1.-w;
            v[j] = b[2*i+j];
            y[j] = d == 0. ? 0. : v[j]*(a/d);
            sum[3] += v[j]*v[j];
            sum[4] += v[j]*v[j]*w;
            sum[5] += y[j]*y[j];
        }
        sum[0] += v[0]*y[0];
        sum[1] += 0.5*(v[0]*y[1]+v[1]*y[0]);
        sum[2] += v[1]*y[1];
    }
    #pragma unroll
    for (int j = 0; j < 6; ++j)
        buf[j][t] = sum[j];
    __syncthreads();
    for (int stride = width/2; stride; stride >>= 1) {
        if (t < stride) {
            #pragma unroll
            for (int j = 0; j < 6; ++j)
                buf[j][t] += buf[j][t+stride];
        }
        __syncthreads();
    }
    if (t < 6)
        out[6*blockIdx.x+t] = buf[t][0];
}
