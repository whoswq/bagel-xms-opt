"""Direct spin-free Hamiltonian action on one or more CSF columns."""
from functools import lru_cache
from pathlib import Path
import numpy as np

from . import graph


@lru_cache(maxsize=3)
def _kernel(name):
    import cupy as cp

    return cp.RawKernel(Path(__file__).with_suffix(".cu").read_text(), name)


class Map:
    def __init__(self, matrix, xp):
        self.xp = xp
        self.rows, self.cols = matrix.shape
        if xp is np:
            self.matrix = matrix
        else:
            if matrix.indices.dtype != np.int32 or matrix.indptr.dtype != np.int32:
                raise OverflowError("32-bit GUGA indices required")
            self.csr = tuple(xp.asarray(x) for x in (matrix.indptr, matrix.indices, matrix.data))

    def __call__(self, x):
        if x.ndim != 2 or x.shape[0] != self.cols or x.dtype != np.float64:
            raise ValueError("incompatible real CSF columns")
        if self.xp is np:
            return self.matrix @ x
        width = x.shape[1]
        out = self.xp.empty((self.rows, width))
        if out.size:
            _kernel("expand_guga")(
                ((out.size + 255) // 256,),
                (256,),
                (*self.csr, self.xp.ascontiguousarray(x), out, np.int32(self.rows), np.int32(width)),
            )
        return out


class Hamiltonian:
    """Use the same spatial generators for the density, H and source terms."""

    def __init__(self, space, xp, cap, *, generators=None):
        self.d, self.a, self.xp, self.cap = len(space), space.a, xp, cap
        matrix = graph.stack(space) if generators is None else generators
        if matrix.shape != (self.a*self.a*self.d, self.d):
            raise ValueError("incompatible GUGA generator stack")
        self.op = Map(matrix, xp)
        self.calls = 0

    def transpose_images(self, images):
        """Sum E_pq^T images[p,q] on the existing graph, with no transposed CSR."""
        a, d, xp = self.a, self.d, self.xp
        if images.ndim != 4 or images.shape[:3] != (a, a, d) or images.dtype != np.float64:
            raise ValueError("expected real generator images in ordered pair layout")
        w = images.shape[-1]
        if xp is np:
            return self.op.matrix.T @ images.reshape(a*a*d, w)
        x = xp.zeros((d, w))
        h = xp.zeros(a*a)
        out = xp.empty_like(x)
        reverse = xp.arange(a*a, dtype=xp.int32).reshape(a, a).T.ravel()
        if out.size:
            _kernel("reduce_guga")(((out.size+255)//256,), (256,),
                                   (*self.op.csr, x, h, xp.ascontiguousarray(images), out,
                                    np.int32(d), np.int32(w), np.int32(a*a),
                                    np.float64(0.), reverse))
        return out

    def bind(self, h, g):
        a, xp = self.a, self.xp
        self.h = xp.ascontiguousarray(h - 0.5 * xp.einsum("pqqs->ps", g)).ravel()
        self.g = xp.ascontiguousarray(g.reshape(a * a, a * a) * 0.5)
        self.packed = False
        if xp is not np:
            self.lookup = xp.arange(a * a, dtype=xp.int32)
            # Test the actual integral block. The ordered implementation
            # remains available if either pair breaks exchange symmetry.
            index = np.arange(a * a).reshape(a, a)
            row, col = np.tril_indices(a)
            ids, rev = index[row, col], index[col, row]
            lut = np.empty_like(index, dtype=np.int32)
            lut[row, col] = lut[col, row] = np.arange(len(ids))
            packed = self.g[xp.asarray(ids)][:, xp.asarray(ids)]
            full = packed[xp.asarray(lut.ravel())][:, xp.asarray(lut.ravel())]
            err = float(xp.max(xp.abs(full - self.g)))
            if err <= 32 * np.finfo(float).eps * max(1.0, float(xp.max(xp.abs(self.g)))):
                self.packed = True
                self.g = xp.ascontiguousarray(packed)
                self.lookup = xp.asarray(lut.ravel())
                self.pairs = xp.asarray(np.column_stack((ids, np.where(ids == rev, -1, rev))), dtype=xp.int32)
        return self

    def _product(self, panel):
        xp, d, w = self.xp, self.d, panel.shape[1]
        if self.packed:
            y = xp.empty((len(self.g), d * w))
            _kernel("expand_pairs")(
                ((y.size + 255) // 256,),
                (256,),
                (*self.op.csr, panel, y, np.int32(d), np.int32(w), self.pairs, np.int32(len(self.g))),
            )
        else:
            y = self.op(panel).reshape(len(self.g), -1)
        return self.g @ y

    def __call__(self, x, shift=0.0):
        d, a, xp = self.d, self.a, self.xp
        if x.shape[0] != d or x.ndim != 2 or x.dtype != np.float64:
            raise ValueError("incompatible Hamiltonian panel")
        size = self.cap // (8 * d * len(self.g) * 3)
        if size < 1:
            raise MemoryError("GUGA Hamiltonian needs space for one column")
        out = xp.empty(x.shape)
        if xp is not np and size < x.shape[1]:
            # Clear unreferenced integral and source panels before planning
            # two equally sized GEMM buffers. Recheck on each power.
            xp.get_default_memory_pool().free_all_blocks()
            available = xp.cuda.runtime.memGetInfo()[0]
            size = max(1, min(size, available // (8 * d * len(self.g) * 3)))
        i = 0
        while i < x.shape[1]:
            panel = xp.ascontiguousarray(x[:, i : i + size])
            w = panel.shape[1]
            try:
                z = self._product(panel)
            except MemoryError:
                if xp is np or w == 1:
                    raise
                size = w // 2
                del panel
                xp.get_default_memory_pool().free_all_blocks()
                continue
            if xp is np:
                z += self.h[:, None] * panel.reshape(1, -1)
                # E_pq^T = E_qp in the orthonormal Shavitt basis.
                z = z.reshape(a, a, d, w).swapaxes(0, 1).reshape(a * a * d, w)
                value = self.op.matrix.T @ z - shift * panel
            else:
                value = xp.empty((d, w))
                _kernel("reduce_guga")(
                    ((d * w + 255) // 256,),
                    (256,),
                    (
                        *self.op.csr,
                        panel,
                        self.h,
                        z,
                        value,
                        np.int32(d),
                        np.int32(w),
                        np.int32(a * a),
                        np.float64(shift),
                        self.lookup,
                    ),
                )
            out[:, i : i + w] = value
            self.calls += 1
            del z, value, panel
            i += w
        return out
