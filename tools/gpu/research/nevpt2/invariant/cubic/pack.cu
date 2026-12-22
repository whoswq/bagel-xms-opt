// One thread per allowed annihilation. Each (spectator, orbital) address
// belongs to exactly one determinant. No atomics or truncation.
extern "C" __global__
void incidence(const double* src, double* dst, const double* sign,
               const int* addr, const int* ids, int count, int k,
               int cols, int m, int gather) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int id = ids[i], a = addr[i];
    int row = a / cols, col = a % cols;
    double phase = sign[id % k];
    for (int j = 0; j < m; ++j) {
        long pos = ((long)row * m + j) * cols + col;
        if (gather)
            dst[(long)id * m + j] = phase * src[pos];
        else
            dst[pos] = phase * src[(long)(id / k) * m + j];
    }
}

// One output per (determinant, removed orbital tuple). The final sum over
// removed tuples is deterministic. Empty columns never enter the dot product.
extern "C" __global__
void sparse_incidence(const double* x, double* output, const double* a,
                      const int* start, const int* col, const int* det,
                      const int* row, const int* ids, int count, int width, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int lo = start[row[i]], hi = start[row[i]+1];
    const double* coeff = a + ((long long)col[i]) * width;
    const double sign = det[i] < 0 ? -1.0 : 1.0;
    for (int k = 0; k < m; ++k) {
        double sum = 0.0;
        for (int j = lo; j < hi; ++j) {
            int d = det[j];
            long long off = ((long long)(d < 0 ? -d : d) - 1) * m;
            double z = x[off+k];
            sum += coeff[col[j]] * (d < 0 ? -z : z);
        }
        output[((long long)ids[i])*m+k] = sign * sum;
    }
}
