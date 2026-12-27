# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional FP64 OpenMP kernels for the host CSF Davidson iteration.

load() returns None if a shared library cannot be loaded or built. Set
BAGEL_CSF_HOST_LIBRARY to an existing library, or CXX to the C++17 compiler.
The caller chooses the NumPy fallback before touching any history rows.
"""
import ctypes as ct
from functools import lru_cache
from operator import index
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
import warnings

import numpy as np


def _array(x, ndim, *, write=False, contiguous=True, dtype=np.float64):
    if (not isinstance(x, np.ndarray) or x.dtype != dtype or x.ndim != ndim
            or not x.flags.aligned or (contiguous and not x.flags.c_contiguous)
            or (write and not x.flags.writeable)):
        raise ValueError(f"Invalid {np.dtype(dtype)} host buffer")
    return x.ctypes.data


def _params(n, rows, roots, tile):
    # Bound the small matrix dimensions before converting products to C int.
    if not 0 < roots <= rows <= 16384 or n < 1 or index(tile) < 1:
        raise ValueError("Invalid history, root count or tile")
    return min(index(tile), 512)


def _check(status):
    if status:
        raise MemoryError("Cannot allocate CSF host reduction scratch")


class _Host:
    def __init__(self, library):
        self.lib = library
        n, i, p, d = ct.c_int64, ct.c_int, ct.c_void_p, ct.c_double
        library.csf_host_projection.argtypes = [n, i, i, i, d, p, p, p]
        library.csf_host_residual.argtypes = [n, i, i, i, i, p, p, p, p, d, p, n, p, p]
        library.csf_host_project_out.argtypes = [n, i, i, i, p, p, p, p, p]
        library.csf_host_normalize.argtypes = [n, i, i, i, i, p, p, p, p, i]
        library.csf_host_pack.argtypes = [n, p, p]
        library.csf_host_unpack.argtypes = [n, p, p, d, p]
        library.csf_host_pack.restype = library.csf_host_unpack.restype = None
        library.csf_host_shift_pack.argtypes = [n, p, i, p, d, d, p]
        library.csf_host_shift_pack.restype = None
        library.csf_host_projection32.argtypes = [n, i, i, i, p, p, p]
        library.csf_host_residual32.argtypes = [*library.csf_host_residual.argtypes, i, p]
        library.csf_host_transfer.argtypes = [p, p, p, p, n, n, n, n, n, n, n, i, i]
        # A prebuilt library from before block verification can still run
        # the original kernels. Its new operations use tiled NumPy instead.
        self.block_kernels = all(hasattr(library, "csf_host_"+name) for name in
                                 ("rotate", "verify_project", "verify_rotate", "sector_overlap"))
        if self.block_kernels:
            library.csf_host_rotate.argtypes = [n, i, i, i, p, p, p, n, i]
            library.csf_host_verify_project.argtypes = [n, i, i, d, p, p, p]
            library.csf_host_verify_rotate.argtypes = [n, i, i, p, p, p, p, p]
            library.csf_host_sector_overlap.argtypes = [n, i, i, i, n, n, p, p, p]

    def rotate(self, v, rot, tile, updates=None):
        """Replace leading rows by rot @ v[:rot.shape[1]] plus an optional update."""
        vp = _array(v, 2, write=True)
        _array(rot, 2, contiguous=False)
        roots, rows = rot.shape
        n = v.shape[1]
        width = _params(n, rows, roots, tile)
        if rows > len(v):
            raise ValueError("Not enough history rows to rotate")
        dp, stride, single = None, 0, False
        if updates is not None:
            single = isinstance(updates, np.ndarray) and updates.dtype == np.float32
            dp = _array(updates, 2, contiguous=False, dtype=np.float32 if single else np.float64)
            if (updates.shape != (roots, n) or updates.strides[1] != updates.itemsize
                    or np.shares_memory(v[:roots], updates)):
                raise ValueError("Incompatible or overlapping rotation update")
            stride = updates.strides[0]//updates.itemsize
        weights = rot.copy(order="C")
        if self.block_kernels:
            _check(self.lib.csf_host_rotate(n, rows, roots, width, vp, weights.ctypes.data,
                                            dp, stride, single))
            return
        from .csf_offload import _tiles
        for sl in _tiles(n, tile):
            z = weights@v[:rows, sl]
            if updates is not None:
                z += updates[:, sl]
            v[:roots, sl] = z

    def verify_project(self, x, images, shift, tile):
        """Shift physical images in place and return X Xᵀ and X (HX−shift X)ᵀ."""
        xp, hp = _array(x, 2), _array(images, 2, write=True)
        roots, n = x.shape
        width = _params(n, roots, roots, tile)
        if images.shape != x.shape or np.shares_memory(x, images):
            raise ValueError("Incompatible physical image buffers")
        out = np.zeros((2, roots, roots))
        s, h = out
        if self.block_kernels:
            _check(self.lib.csf_host_verify_project(n, roots, width, shift, xp, hp, out.ctypes.data))
        else:
            from .csf_offload import _tiles
            for sl in _tiles(n, tile):
                a, y = x[:, sl], images[:, sl]
                y -= shift*a
                s += a@a.T
                h += a@y.T
        return s, h

    def verify_rotate(self, x, images, rot, e, tile):
        """Rotate X in place and return squared residual norms and its new metric."""
        xp, hp = _array(x, 2, write=True), _array(images, 2)
        _array(rot, 2, contiguous=False)
        _array(e, 1, contiguous=False)
        roots, n = x.shape
        width = _params(n, roots, roots, tile)
        if (images.shape != x.shape or np.shares_memory(x, images)
                or rot.shape != (roots, roots) or e.shape != (roots,)):
            raise ValueError("Incompatible block verification buffers")
        weights, energies = rot.copy(order="C"), e.copy(order="C")
        out = np.zeros(roots*(1+roots))
        norms, metric = out[:roots], out[roots:].reshape(roots, roots)
        if self.block_kernels:
            _check(self.lib.csf_host_verify_rotate(n, roots, width, xp, hp, weights.ctypes.data,
                                                   energies.ctypes.data, out.ctypes.data))
        else:
            from .csf_offload import _tiles
            for sl in _tiles(n, tile):
                z = weights@x[:, sl]
                r = weights@images[:, sl] - energies[:, None]*z
                norms += np.einsum("ij,ij->i", r, r)
                metric += z@z.T
                x[:, sl] = z
        return norms, metric

    def sector_overlap(self, source, x, part, tile=512):
        """Form the complete rectangular source-by-solution block on one sector."""
        sp, xp = _array(source, 2), _array(x, 2)
        roots, n = source.shape
        rows = len(x)
        width = _params(n, max(rows, roots), min(rows, roots), tile)
        if n != x.shape[1]:
            raise ValueError("Incompatible sector dimensions")
        if not self.block_kernels or not isinstance(part, slice) or part.step not in (None, 1):
            return source[:, part]@x[:, part].T
        start, stop, _ = part.indices(n)
        out = np.zeros((roots, rows))
        if start < stop:
            _check(self.lib.csf_host_sector_overlap(n, roots, rows, width, start, stop-start,
                                                    sp, xp, out.ctypes.data))
        return out

    def transfer(self, x, buf, address, weight, write):
        """Gather spin rows into buf or scatter-add them to x in slot order.

        The input to scatter may be a transposed sparse-product view. Gather
        requires contiguous output so that independent workers cannot alias.
        """
        write = bool(write)
        if not isinstance(x, np.ndarray) or x.dtype not in (np.float32, np.float64):
            raise ValueError("Expected real FP32 or FP64 spin rows")
        xp = _array(x, 2, write=write, dtype=x.dtype)
        bp = _array(buf, 3, write=not write, contiguous=not write, dtype=x.dtype)
        ap = _array(address, 2, dtype=np.int32)
        wp = _array(weight, 2)
        size, spin = x.shape
        out = x if write else buf
        if (spin < 1 or buf.shape != (*address.shape, spin) or weight.shape != address.shape
                or np.shares_memory(x, buf) or np.shares_memory(out, address)
                or np.shares_memory(out, weight)):
            raise ValueError("Incompatible spin panel buffers")
        strides = tuple(s//buf.itemsize for s in buf.strides)
        if self.lib.csf_host_transfer(xp, bp, ap, wp, size, spin, address.size,
                                      address.shape[1], *strides, x.dtype == np.float32, write):
            raise IndexError("Spatial index outside the spin row table")

    def shift_pack(self, image, x, y, shift, constant=0.):
        """Round the energy-shifted correction to FP32 exactly once on receipt."""
        reduced = image.dtype == np.float32
        ip = _array(image, 1, dtype=np.float32 if reduced else np.float64)
        xp = _array(x, 1)
        yp = _array(y, 1, write=True, dtype=np.float32)
        if (x.shape != y.shape or x.shape != image.shape or np.shares_memory(x, y)
                or np.shares_memory(image, y)):
            raise ValueError("Incompatible compressed image buffers")
        self.lib.csf_host_shift_pack(len(x), ip, reduced, xp, constant, shift, yp)

    def projection32(self, v, images, tile):
        """Accumulate overlaps against already shifted FP32 correction images."""
        vp, hp = _array(v, 2), _array(images, 2, dtype=np.float32)
        rows, n = v.shape
        roots = len(images)
        tile = _params(n, rows, roots, tile)
        if images.shape[1] != n:
            raise ValueError("Incompatible projection buffers")
        out = np.empty((roots, rows))
        _check(self.lib.csf_host_projection32(n, roots, rows, tile, vp, hp, out.ctypes.data))
        return out

    def stage(self, buf, x, y=None, constant=0.):
        """Pack an FP64 direction or unpack the reduced action into a new row."""
        if (not isinstance(buf, np.ndarray) or buf.shape != x.shape or buf.dtype != np.float32
                or not buf.flags.c_contiguous or not buf.flags.aligned or np.shares_memory(x, buf)):
            raise ValueError("Expected a separate contiguous FP32 tile")
        xp = _array(x, 1)
        if y is None:
            if not buf.flags.writeable:
                raise ValueError("Read-only transfer tile")
            self.lib.csf_host_pack(len(x), xp, buf.ctypes.data)
        else:
            yp = _array(y, 1, write=True)
            if x.shape != y.shape or np.shares_memory(y, buf) or np.shares_memory(y, x):
                raise ValueError("Expected a separate host output")
            self.lib.csf_host_unpack(len(x), buf.ctypes.data, xp, constant, yp)

    def projection(self, v, hv, rows, end, shift, tile):
        """Shift new images in place and form their overlaps with all columns."""
        rows, end = index(rows), index(end)
        vp, hp = _array(v, 2), _array(hv, 2, write=True)
        n = v.shape[1]
        tile = _params(n, end, end-rows, tile)
        if hv.shape != v.shape or end > len(v) or np.shares_memory(v, hv):
            raise ValueError("Incompatible projection buffers")
        out = np.empty((end-rows, end))
        _check(self.lib.csf_host_projection(n, rows, end, tile, shift, vp, hp, out.ctypes.data))
        return out

    def residual(self, v, hv, rot, w, shift, diag, trial, restart, tile, *, tail=None):
        """Compute residuals, corrections, Z V^T and Z (HV)^T in one cache pass."""
        restart = bool(restart)
        vp = _array(v, 2, write=restart)
        hp = _array(hv, 2, write=restart)
        dp = _array(diag, 1, contiguous=False)
        tp = _array(trial, 2, write=True)
        rows, n = v.shape
        roots = len(w)
        tile = _params(n, rows, roots, tile)
        split = tail is not None
        retained = len(rot)
        width = retained if restart else rows
        if (hv.shape != (roots if split else rows, n) or trial.shape != (roots, n)
                or diag.shape != (n,) or rot.shape != (retained, rows) or w.shape != (roots,)
                or not roots <= retained <= rows or (retained != roots and not (split and restart))
                or np.shares_memory(v, hv) or np.shares_memory(trial, hv)
                or np.shares_memory(trial, v[:width]) or np.shares_memory(diag, trial)
                or (np.shares_memory(trial, v) and (tp-vp) % (n*v.itemsize))
                or (restart and (np.shares_memory(diag, v) or np.shares_memory(diag, hv)))):
            raise ValueError("Incompatible or overlapping residual buffers")
        if split:
            tailp = _array(tail, 2, write=restart, dtype=np.float32)
            if (tail.shape != (rows-roots, n) or
                    any(np.shares_memory(tail, other) for other in (v, hv, trial, diag))):
                raise ValueError("Incompatible or overlapping compressed image rows")
        # The small Ritz coefficients may be views into an overwritten array.
        weights, energies = rot.copy(order="C"), w.copy(order="C")
        size = roots*(1+2*width)
        out = np.empty(size+(retained-roots)*width)
        args = (n, rows, roots, tile, restart, vp, hp, _array(weights, 2), _array(energies, 1),
                shift, dp, diag.strides[0]//8, tp, out.ctypes.data)
        if split:
            _check(self.lib.csf_host_residual32(*args, retained, tailp))
        else:
            _check(self.lib.csf_host_residual(*args))
        b, c = out[roots:size].reshape(2, roots, width)
        result = np.sqrt(out[:roots]), b, c
        return (*result, out[size:].reshape(-1, width)) if split else result

    def expand(self, v, trial, b, c, proj, active, tile):
        """Project twice when necessary, retaining the solver's FP64 rank test."""
        vp, tp = _array(v, 2, write=True), _array(trial, 2, write=True)
        n, rows, roots = v.shape[1], len(proj), len(active)
        tile = _params(n, rows, roots, tile)
        ids = np.asarray(active)
        _array(proj, 2, contiguous=False)
        _array(c, 2, contiguous=False)
        if (proj.shape != (rows, rows) or trial.shape[1] != n or rows > len(v)
                or b.shape != (len(trial), rows) or c.shape != b.shape
                or ids.shape != (roots,) or ids.dtype.kind not in "iu"
                or ids[0] < 0 or ids[-1] >= len(trial) or np.any(ids[1:] <= ids[:-1])
                or np.shares_memory(proj, trial) or np.shares_memory(proj, v)
                or (np.shares_memory(trial, v) and tp != vp+rows*n*v.itemsize)):
            raise ValueError("Incompatible expansion buffers or active roots")
        b, c = np.ascontiguousarray(b[ids]), c[ids]
        ids = ids.astype(np.int32)
        out = np.empty(roots*(rows+roots))
        _check(self.lib.csf_host_project_out(n, rows, roots, tile, vp, tp, ids.ctypes.data,
                                             _array(b, 2), out.ctypes.data))
        b2 = out[:roots*rows].reshape(roots, rows)
        gram = out[roots*rows:].reshape(roots, roots)-b2@b2.T
        lam, u = np.linalg.eigh((gram+gram.T)*0.5)
        keep = lam > max(1.e-30, lam[-1]*1.e-13)
        r = np.ascontiguousarray((u[:, keep]/np.sqrt(lam[keep])).T)
        if not len(r) or rows+len(r) > len(v):
            raise ArithmeticError("Invalid rank of the CSF Davidson expansion")
        again = bool(np.max(abs(r@b2)) > 8.e-15)
        _check(self.lib.csf_host_normalize(n, rows, roots, len(r), tile, vp, tp, b2.ctypes.data,
                                          r.ctypes.data, again))
        from .csf_offload import _guard_expansion
        cross = r@(c-(b+b2 if again else b)@proj)
        return _guard_expansion(v, proj, cross, gram, r, tile)


@lru_cache(maxsize=1)
def _load(path, compiler):
    try:
        if path:
            return _Host(ct.CDLL(str(Path(path).resolve(strict=True))))
        source = Path(__file__).with_suffix(".cc")
        with TemporaryDirectory() as folder:
            lib = Path(folder)/"csf_host.so"
            subprocess.run([*shlex.split(compiler), "-O3", "-std=c++17", "-march=native",
                            "-fno-fast-math", "-ffp-contract=off", "-fopenmp", "-fPIC",
                            "-shared", str(source), "-o", str(lib)],
                           check=True, capture_output=True)
            return _Host(ct.CDLL(str(lib)))
    except (OSError, ValueError, AttributeError, subprocess.CalledProcessError) as exc:
        warnings.warn(f"CSF host accelerator unavailable, using NumPy ({exc})", RuntimeWarning)
        return None


def load():
    return _load(os.environ.get("BAGEL_CSF_HOST_LIBRARY"), os.environ.get("CXX", "c++"))
