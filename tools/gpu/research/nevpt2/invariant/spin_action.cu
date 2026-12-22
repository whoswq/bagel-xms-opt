// One subwarp per active determinant and group of independent right-hand sides.
// Links in the opposite-spin CSR have uniform degree for fixed (n_alpha,n_beta).
// The same-spin terms act on the two axes of the determinant product separately.
extern "C" __global__ void spin_action(
    const double *__restrict__ mixed, const int *__restrict__ column,
    const double *__restrict__ left, const int *__restrict__ li, int nl,
    const double *__restrict__ right, const int *__restrict__ ri, int nr,
    const double *__restrict__ x, double *__restrict__ y,
    int na, int nb, int width, int degree, int lanes, double shift) {
    int lane = threadIdx.x % lanes;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
    int j = blockIdx.y * lanes + lane;
    if (row >= na * nb || j >= width) return;
    int alpha = row / nb;
    int beta = row % nb;
    x += j;
    const int base = row * degree;
    double sum = shift * x[row * width];
    #pragma unroll 16
    for (int e = 0; e < degree; ++e) {
        sum = fma(mixed[base + e], x[column[base + e] * width], sum);
    }
    #pragma unroll 8
    for (int i = 0; i < nl; ++i) {
        int k = nl == na ? i : li[alpha * nl + i];
        sum = fma(left[alpha * nl + i], x[(k * nb + beta) * width], sum);
    }
    #pragma unroll 8
    for (int i = 0; i < nr; ++i) {
        int k = nr == nb ? i : ri[beta * nr + i];
        sum = fma(right[beta * nr + i], x[(alpha * nb + k) * width], sum);
    }
    y[row * width + j] = sum;
}
