# SPDX-License-Identifier: GPL-3.0-or-later
"""Short-row CSF transforms on panels whose spatial index runs slowest."""
import numpy as np

# One warp writes 32 successive spin columns per row. Each warp reuses a
# page of the transform on consecutive rows of the spatial panel. Padding
# references a valid column and never drops a small nonzero coefficient.
_SOURCE = r"""
typedef VALUE real;
extern "C" __global__ void csf_panel(const real* __restrict__ x,
                                     real* __restrict__ y,
                                     const int* __restrict__ offsets,
                                     const int* __restrict__ col,
                                     const real* __restrict__ coef,
                                     const int* __restrict__ row,
                                     int nr, int k, int d) {
    const int lane = threadIdx.x & 31;
    const int group = blockIdx.x;
    int c = group*32+lane;
    int begin = offsets[group], end = offsets[group+1];
    if (c >= d) return;
    const int out = row[c];
    const int step = blockDim.x/32;
    for (int r = blockIdx.y * (step*REPEAT) + threadIdx.x/32;
         r < nr; r += gridDim.y * (step*REPEAT)) {
        real v[REPEAT] = {};
        for (int j = begin+lane; j < end; j += 32) {
            const int a = col[j];
            const real b = coef[j];
            #pragma unroll
            for (int t=0; t<REPEAT; t++) {
                int i=r+t*step;
                if (i < nr) v[t] += x[(long long)i*k+a]*b;
            }
        }
        #pragma unroll
        for (int t=0; t<REPEAT; t++) {
            int i=r+t*step;
            if (i < nr) y[(long long)i*d+out] = v[t];
        }
    }
}
"""

# The orbital GEMM has one factor for every spectator. Fold its spectator
# and spin columns together as part of the two sparse spin transforms.
# Ordinary layout [batch, orbital, spin] is used by the CSF operators.
# Packed layout [orbital, active, batch, lower] is used by the GEMM.
_PACKED = r"""
extern "C" __global__ void spin_columns(const float* __restrict__ x,
                                        float* __restrict__ y,
                                        const int* __restrict__ offsets,
                                        const int* __restrict__ col,
                                        const float* __restrict__ coef,
                                        const int* __restrict__ row,
                                        int batch, int n, int k, int d, int lower, int add) {
    const int lane = threadIdx.x & 31;
    const int group = blockIdx.x;
    const int c = group*32+lane;
    if (c >= d) return;
    const int out = row[c];
    const int step = blockDim.x/32;
    const int end = offsets[group+1];
    const long long stride = (long long)(batch-1)*lower;
    const long long pos = ENCODE ? out + (out/lower)*stride : out;
    const int nr = batch*n;
    for (int r=blockIdx.y*(step*REPEAT)+threadIdx.x/32; r<nr; r+=gridDim.y*(step*REPEAT)) {
        long long input[REPEAT], output[REPEAT];
        float v[REPEAT] = {};
        #pragma unroll
        for (int t=0; t<REPEAT; ++t) {
            const int i = r+t*step, b = i/n, p = i-b*n;
            const long long packed = (long long)p*batch*(ENCODE ? d : k)+(long long)b*lower;
            input[t] = ENCODE ? (long long)i*k : packed;
            output[t] = (ENCODE ? packed : (long long)i*d)+pos;
        }
        for (int j=offsets[group]+lane; j<end; j+=32) {
            const int a = col[j];
            const long long ix = ENCODE ? a : a+(a/lower)*stride;
            const float w = coef[j];
            #pragma unroll
            for (int t=0; t<REPEAT; ++t)
                if (r+t*step < nr) v[t] += x[input[t]+ix]*w;
        }
        #pragma unroll
        for (int t=0; t<REPEAT; ++t)
            if (r+t*step < nr) {
                if (add) y[output[t]] += v[t];
                else y[output[t]] = v[t];
            }
    }
}
"""


def _pages(a, sort):
    """Pack a host CSR transform in pages along the spin dimension."""
    count = np.diff(a.indptr)
    order = np.argsort(-count, kind="stable") if sort else np.arange(len(count))
    lengths = np.maximum.reduceat(count[order], np.arange(0, len(count), 32))
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)*32]
    if offsets[-1] >= 1 << 31:
        raise OverflowError("Packed spin transform exceeds signed 32-bit indices")
    indices = np.zeros(offsets[-1], dtype=np.int32)
    values = np.zeros(offsets[-1], dtype=a.dtype)
    for i, r in enumerate(order):
        start = offsets[i//32]+i%32
        sl = slice(start, start+count[r]*32, 32)
        seg = slice(a.indptr[r], a.indptr[r+1])
        indices[sl] = a.indices[seg]
        values[sl] = a.data[seg]
    return offsets.astype(np.int32), indices, values, order.astype(np.int32)


class SpinPanel:
    """Multiply a static spin transform by a column-major spatial panel."""

    def __init__(self, a, xp, *, sort=False, repeat=2):
        self.xp, self.shape, self.dtype = xp, a.shape, a.dtype
        if a.dtype not in (np.float32, np.float64) or min(a.shape) < 1 or repeat not in (1, 2, 4):
            raise ValueError("Invalid spin panel format")
        self.pages = tuple(xp.asarray(q) for q in _pages(a, sort))
        real = "double" if a.dtype == np.float64 else "float"
        src = _SOURCE.replace("VALUE", real).replace("REPEAT", str(repeat))
        self.kernel = xp.RawKernel(src, "csf_panel")
        self.repeat = repeat
        self._packed = {}

    def columns(self, x, *, lower=None, orbitals=None, out=None, accumulate=True):
        """Encode by specifying lower, or decode by specifying orbitals.

        Both directions accumulate if given a contiguous destination.
        """
        d, k = self.shape
        encode = lower is not None
        if (x.ndim != 3 or not x.flags.c_contiguous or not x.size or
                self.dtype != np.float32 or x.dtype != self.dtype or encode == (orbitals is not None)):
            raise ValueError("Expected a contiguous FP32 spin panel and one layout direction")
        if encode:
            batch, n, spin = x.shape
            if lower < 1 or d % lower or spin != k:
                raise ValueError("Invalid lower spin count")
            shape = (n*(d//lower), batch, lower)
        else:
            width, batch, lower = x.shape
            n = orbitals
            if n < 1 or n*k != width*lower or k % lower:
                raise ValueError("Invalid orbital count")
            shape = (batch, n, d)
        if max(batch*n, d, k) >= 1 << 30:
            raise OverflowError("Spin dimensions exceed kernel limits")
        add = out is not None and accumulate
        if out is None:
            out = self.xp.empty(shape, dtype=x.dtype)
        elif out.shape != shape or not out.flags.c_contiguous or out.dtype != x.dtype:
            raise ValueError("Invalid spin panel destination")
        if encode not in self._packed:
            repeat = self.repeat if encode else 1
            src = _PACKED.replace("REPEAT", str(repeat)).replace("ENCODE", str(int(encode)))
            self._packed[encode] = self.xp.RawKernel(src, "spin_columns")
        step = 4*(self.repeat if encode else 1)
        grid = ((d+31)//32, min(65535, (batch*n+step-1)//step))
        self._packed[encode](grid, (128,), (x, out, *self.pages, np.int32(batch), np.int32(n),
                                           np.int32(k), np.int32(d), np.int32(lower), np.int32(add)))
        return out

    def __matmul__(self, b):
        d, k = self.shape
        if b.ndim != 2 or b.shape[0] != k or b.dtype != self.dtype:
            raise ValueError("Incompatible spin transform")
        n = b.shape[1]
        if max(n, d, k) >= 1 << 30:
            raise OverflowError("Spin dimensions exceed kernel limits")
        y = self.xp.empty((n, d), dtype=b.dtype)
        if n:
            grid = ((d+31)//32, min(65535, (n+4*self.repeat-1)//(4*self.repeat)))
            self.kernel(grid, (128,), (self.xp.ascontiguousarray(b.T), y, *self.pages,
                                       np.int32(n), np.int32(k), np.int32(d)))
        return y.T


# A warp traverses a spin row, so all lanes access the same slot and
# coefficient. The gather and each half of the fold have unique outputs.
_PAIR = r"""
typedef VALUE real;
extern "C" __global__ void pair_tile(real* x, real* a, const long long* addr,
                                      const long long* loc, const real* weights,
                                      long long row_stride, long long pair_stride,
                                      long long stride, int spin, int width,
                                      int count, int rows, int add) {
    const int lane = threadIdx.x & 31;
    const int k = blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (k >= count) return;
    const long long i = addr[k]*pair_stride;
    const long long j = (add ? loc[k] : (long long)k)*width;
    const real w = weights[k];
    for (int r=blockIdx.y; r<rows; r+=gridDim.y) {
        real* X=x+row_stride*r+i;
        real* A=a+stride*r+j;
        for (int c=lane; c<spin; c+=32) {
            if (add) X[c] += A[c]*w;
            else     A[c] = X[c]*w;
        }
    }
}
"""


class PairTile:
    def __init__(self, xp, dtype):
        self.dtype = np.dtype(dtype)
        real = "double" if self.dtype == np.float64 else "float"
        self.kernel = xp.RawKernel(_PAIR.replace("VALUE", real), "pair_tile")

    def __call__(self, x, a, part, addr, weights, loc=None):
        if not addr.size:
            return
        item = self.dtype.itemsize
        if (x.strides[-1] != item or not a.flags.c_contiguous or
                x.dtype != self.dtype or a.dtype != self.dtype or weights.dtype != self.dtype or
                addr.dtype != np.int64 or (loc is not None and loc.dtype != np.int64) or
                x.shape[-1] != part.stop-part.start or x.shape[0] != a.shape[0] or
                max(x.shape[0], x.shape[-1], a.shape[-1], addr.size) >= 1 << 30):
            raise ValueError("Invalid pair panel dimensions or type")
        grid = ((addr.size+7)//8, min(len(x), 65535))
        args = (x, a[..., part], addr, addr if loc is None else loc, weights,
                np.int64(x.strides[0]//item), np.int64(x.strides[1]//item),
                np.int64(a.strides[0]//item), np.int32(x.shape[-1]), np.int32(a.shape[-1]),
                np.int32(addr.size), np.int32(len(x)), np.int32(loc is not None))
        self.kernel(grid, (256,), args)
