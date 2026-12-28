// SPDX-License-Identifier: GPL-3.0-or-later
// A is row-major, X is stored as a few contiguous vectors. Adapt the
// split contraction and row strips used by the CASSCF Davidson kernels.
constexpr int width = PANEL_WIDTH;
extern "C" __global__ void project(int rows, int cols, const double* __restrict__ a,
    const double* __restrict__ x, double* __restrict__ part) {
    const int row = blockIdx.x;
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    __shared__ double sums[width][8];
    double v[width] = {};
    for (int k = blockDim.x*blockIdx.y+t; k < cols; k += blockDim.x*gridDim.y) {
        double b = a[(long long)cols*row+k];
        #pragma unroll
        for (int j=0; j<width; ++j) v[j] = fma(b, x[(long long)cols*j+k], v[j]);
    }
    #pragma unroll
    for (int j=0; j<width; ++j) {
        for (int s=16; s; s/=2) v[j] += __shfl_down_sync(0xffffffffu, v[j], s);
        if (!lane) sums[j][warp] = v[j];
    }
    __syncthreads();
    if (t<width) {
        double z = sums[t][0];
        #pragma unroll
        for (int j=1; j<8; ++j) z += sums[t][j];
        part[((long long)blockIdx.y*rows+row)*width+t] = z;
    }
}

extern "C" __global__ void expand(int rows, int cols, const double* __restrict__ a,
    const double* __restrict__ x, double* __restrict__ part) {
    const int col = blockIdx.x*blockDim.x+threadIdx.x;
    if (col >= cols) return;
    double v[width] = {};
    #pragma unroll 4
    for (int i=blockIdx.y; i<rows; i+=gridDim.y) {
        const double b = a[(long long)i*cols+col];
        #pragma unroll
        for (int j=0; j<width; ++j) v[j] = fma(b, x[(long long)j*rows+i], v[j]);
    }
    #pragma unroll
    for (int j=0; j<width; ++j) part[((long long)blockIdx.y*width+j)*cols+col] = v[j];
}
