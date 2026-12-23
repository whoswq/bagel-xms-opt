// Ordered orbital pairs. Both source arrays are strided views of one Gram tile
// or two transposed tiles of the full integral tensor. One reduction per CTA.
extern "C" __global__ void sum_pair(
    const double* direct, const double* exchange, const double* left, const double* right,
    long long size, int p, int nb, double s,
    long long da, long long di, long long db, long long dj,
    long long ea, long long ei, long long eb, long long ej, double* out) {
    constexpr int width = 256;
    __shared__ double sums[4][width];
    const int lane = threadIdx.x;
    double sum[4] = {};
    for (long long t = blockIdx.x * width + lane; t < size; t += gridDim.x * width) {
        const long long row = t / (nb * p);
        const int col = t % (nb * p);
        const int a = row / p, i = row % p, b = col / p, j = col % p;
        const double x = direct[a*da + i*di + b*db + j*dj];
        const double y = exchange[a*ea + i*ei + b*eb + j*ej];
        const double w = x * (2*x-y);
        const double d = left[row] + right[col];
        const double z = -s*d*d;
        const double damp = exp(z);
        const double f = d == 0. ? 0. : (z > -0.25 ? -expm1(z) : 1.-damp)/d;
        sum[0] += w*f;
        sum[1] += w;
        sum[2] += w*damp;
        sum[3] += w*f*f;
    }
    #pragma unroll
    for (int k=0; k<4; ++k) sums[k][lane] = sum[k];
    __syncthreads();
    for (int span=width/2; span; span/=2) {
        if (lane < span) {
            #pragma unroll
            for (int k=0; k<4; ++k) sums[k][lane] += sums[k][lane+span];
        }
        __syncthreads();
    }
    if (lane < 4) out[4*blockIdx.x+lane] = sums[lane][0];
}
