"""Sparse annihilation rows for a serial C++ kernel or one CuPy device."""
import ctypes as ct
from pathlib import Path

import numpy as np

from dyall import check


class Rows:
    """A shared host CSR layout for sparse CPU and single-device actions."""

    def add(self, labels, addr, ids, nrows, signs, same, ndet):
        size, k = len(labels[0]), len(signs)
        perm = np.argsort(addr, kind='stable')
        a, i = addr[perm], ids[perm]
        rows = np.bincount(a // size, minlength=nrows)
        check(
            len(rows) == nrows and rows.max() <= size and 0 <= i.min() and i.max() < ndet * k,
            'invalid sparse annihilator',
        )
        check(a[0] >= 0 and np.all(a[1:] > a[:-1]), 'invalid sparse addresses')
        start = np.empty(nrows + 1, dtype=np.int32)
        start[0] = 0
        np.cumsum(rows, out=start[1:])
        det = ((i // k + 1) * signs[i % k]).astype(np.int32)
        self.products += int(rows @ rows)
        return (start, (a % size).astype(np.int32), det), (a // size).astype(np.int32), i.astype(np.int32)


class Sparse(Rows):
    def __init__(self, library):
        lib = ct.CDLL(str(Path(library).resolve()))
        self.call = lib.dyall_sparse
        self.density = lib.dyall_density
        fp = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags='C_CONTIGUOUS')
        ip = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS')
        self.call.argtypes = [fp] * 3 + [ct.c_int] * 3 + [ip] * 3
        self.call.restype = ct.c_int
        self.density.argtypes = self.call.argtypes
        self.density.restype = ct.c_int
        self.groups = []
        self.products = 0

    def add(self, labels, addr, ids, nrows, signs, same, ndet):
        csr, _, _ = super().add(labels, addr, ids, nrows, signs, same, ndet)
        self.groups.append((same, labels, *csr))

    def apply(self, x, v, indices):
        c, h, g = v
        y = c * x
        for same, labels, start, col, det in self.groups:
            ix = indices(labels)
            a = (h if len(labels) == 1 else g)[ix]
            if same:
                a -= g.swapaxes(1, 3)[ix]
            status = self.call(
                x, y, np.ascontiguousarray(a), len(a), x.shape[1], len(start) - 1, start, col, det
            )
            check(status == 0, 'sparse action allocation failed')
        return y

    def densities(self, x, w):
        x = np.ascontiguousarray(x)
        weighted = np.ascontiguousarray(x @ w)
        for same, labels, start, col, det in self.groups:
            size = len(labels[0])
            value = np.zeros((size, size))
            status = self.density(x, weighted, value, size, x.shape[1], len(start) - 1, start, col, det)
            check(status == 0, 'sparse density allocation failed')
            yield same, labels, value


class CudaRows(Rows):
    def __init__(self, xp):
        self.xp = xp
        self.groups = []
        self.products = 0
        self.kernel = xp.RawKernel(Path(__file__).with_name('pack.cu').read_text(), 'sparse_incidence')

    def add(self, labels, addr, ids, nrows, signs, same, ndet):
        csr, row, order = super().add(labels, addr, ids, nrows, signs, same, ndet)
        self.groups.append((same, labels, len(signs), tuple(self.xp.asarray(x) for x in (*csr, row, order))))

    def apply(self, x, v, indices):
        from dyall import _host

        xp = self.xp
        c, h, g = v
        out = c * x
        # Spin words share k only when they have the same number of removals.
        # Start a new workspace at each group boundary recorded by the planner.
        m, workspace = x.shape[1], None
        for item in self.groups:
            if item is None:
                out += workspace.reshape(len(x), -1, m).sum(axis=1)
                workspace = None
                continue
            same, labels, k, arrays = item
            if workspace is None:
                workspace = xp.empty((len(x) * k, m), dtype=x.dtype)
            ix = indices(labels)
            a = (h if len(labels) == 1 else g)[ix]
            if same:
                a -= g.swapaxes(1, 3)[ix]
            mat = xp.asarray(np.ascontiguousarray(a, dtype=np.float64))
            count = len(arrays[-1])
            self.kernel(
                ((count + 255) // 256,),
                (256,),
                (x, workspace, mat, *arrays, np.int32(count), np.int32(len(a)), np.int32(m)),
            )
        return _host(out)

    def densities(self, x, w):
        # Use the same rows on the host for the optional adjoint.
        for item in self.groups:
            if item is None:
                continue
            same, labels, k, arrays = item
            start, col, det = (a.get() for a in arrays[:3])
            value = np.zeros((len(labels[0]),) * 2)
            # Reuse equal-width rows in small batches without a dense determinant space.
            width = np.diff(start)
            signed_x = x[abs(det) - 1] * np.sign(det[:, None])
            for n in np.unique(width):
                rows = np.flatnonzero(width == n)
                size = max(1, 262144 // (n * n))
                for t in range(0, len(rows), size):
                    idx = start[rows[t : t + size], None] + np.arange(n)
                    panel = signed_x[idx]
                    np.add.at(
                        value,
                        (col[idx][:, :, None], col[idx][:, None, :]),
                        (panel @ w) @ panel.transpose(0, 2, 1),
                    )
            yield same, labels, value
