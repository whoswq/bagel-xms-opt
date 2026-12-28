# SPDX-License-Identifier: GPL-3.0-or-later
"""MO density fitting and damped closed-shell pairs for real spin-free methods.

Input factors have shape (auxiliary, MO, MO) and are already whitened.
The method-specific orbital rotations, flow parameter and model-space
projections remain with the callers.
"""
from functools import lru_cache
from math import isqrt
from operator import matmul
from pathlib import Path
import warnings

import numpy as np


def as_host(xp, x):
    """Copy device storage to the host only for arrays owned by xp."""
    return xp.asnumpy(x) if xp is not np and isinstance(x, xp.ndarray) else x


def device_budget(xp, *, reuse_pool=False):
    """Leave a fifth of free memory to the runtime and library workspaces."""
    free = xp.cuda.runtime.memGetInfo()[0]
    if reuse_pool:
        free += xp.get_default_memory_pool().free_bytes()
    return int(.8*free)


def workspace_bytes(xp, max_mib, *, reuse_pool=False):
    """Limit a positive MiB request to 80% of free device memory."""
    if not 0 < max_mib < np.inf:
        raise ValueError("finite positive workspace in MiB required")
    cap = int(max_mib * 2**20)
    if xp is not np:
        cap = min(cap, device_budget(xp, reuse_pool=reuse_pool))
    return cap


def require_finite(xp, x):
    if not bool(xp.isfinite(x).all()):
        raise ValueError("non-finite integral or contraction")


def fold_fock(h, b, c, a, k, dm, xp, cap):
    """Fold the closed shells and the spin-summed active density.

    Return the full closed-shell Fock matrix, the state-averaged Fock
    matrix without the frozen core, and the corresponding (MO, occupied,
    auxiliary) factors. The workspace cap is in bytes.
    """
    n, q = len(h), b.shape[0]
    o = c + a
    retained = (n - k) * (o - k) * q
    room = cap // 8 - max(4 * retained, retained + 8 * n * n)
    fortran = isinstance(b, np.ndarray) and b.flags.f_contiguous
    plane = n * q if fortran else n * n
    if room < 3 * plane:
        raise MemoryError("insufficient workspace for DF factors and one slab")
    width = max(1, min(32 * 2**20, room // 3) // plane)
    leg = xp.empty((n - k, o - k, q), dtype=xp.float64)
    fc = xp.array(h, copy=True)
    fa = xp.zeros_like(fc)
    valid = xp.asarray(True)
    if fortran:
        # A native BAGEL MO array has contiguous slabs in its last index.
        closed = np.trace(b[:, :c, :c], axis1=1, axis2=2, dtype=np.float64)
        active = np.einsum("Quv,vu->Q", b[:, c:o, c:o], dm, dtype=np.float64)
        charges = xp.asarray(np.column_stack((2 * closed, active)))
        for start in range(0, n, width):
            stop = min(n, start + width)
            block = xp.asarray(b[:, :, start:stop].transpose(2, 1, 0), dtype=xp.float64, order="C")
            valid &= xp.isfinite(block).all()
            j = (block.reshape(-1, q) @ charges).reshape(stop - start, n, 2)
            fc[:, start:stop] += j[:, :, 0].T
            fa[:, start:stop] = j[:, :, 1].T
            if start < c:
                occupied = block[: c - start].transpose(1, 0, 2).reshape(n, -1)
                fc -= occupied @ occupied.T
                del occupied
            lo, hi = max(k, start), min(o, stop)
            if lo < hi:
                leg[:, lo - k : hi - k] = block[lo - start : hi - start, k:].transpose(1, 0, 2)
            del block
    else:
        # C layout and direct on-device AO->MO producers stream along Q.
        d = xp.asarray(dm.T.ravel())
        for start in range(0, q, width):
            sl = slice(start, min(q, start + width))
            block = xp.asarray(b[sl], dtype=xp.float64, order="C")
            if block.shape != (sl.stop - sl.start, n, n):
                raise ValueError("incomplete DF slab")
            valid &= xp.isfinite(block).all()
            closed = xp.trace(block[:, :c, :c], axis1=1, axis2=2) if c else xp.zeros(len(block))
            active = block[:, c:o, c:o].reshape(len(block), -1) @ d
            j = (xp.stack((2 * closed, active)) @ block.reshape(len(block), -1)).reshape(2, n, n)
            fc += j[0]
            fa += j[1]
            if c:
                occupied = block[:, :, :c].transpose(1, 0, 2).reshape(n, -1)
                fc -= occupied @ occupied.T
                del occupied
            leg[:, :, sl] = block[:, k:, k:o].transpose(1, 2, 0)
            del block
    if not bool(valid):
        raise ValueError("non-finite DF factor")
    # Only the unfrozen block enters the external Fock diagonalization.
    la = xp.ascontiguousarray(leg[:, c - k :])
    f = fc[k:, k:] + fa[k:, k:]
    f -= 0.5 * ((xp.asarray(dm) @ la).reshape(n - k, -1) @ la.reshape(n - k, -1).T)
    return fc, f, leg


class DFFactors:
    """Store one active pair against all pairs. Other blocks use tiled GEMMs."""

    def __init__(self, leg, p, xp, cap):
        n, o, q = leg.shape
        self.shape = (n, o, n, o)
        self.dtype = leg.dtype
        self.xp, self.leg, self.p, self.cap = xp, leg, p, cap
        rows = np.arange(n * o).reshape(n, o)
        # Keep both orientations. DF factors need not be bitwise symmetric.
        selected = np.concatenate((rows[:, p:].ravel(), rows[p:o, :p].ravel()))
        self.rect = None
        if 8 * len(selected) * (n * o + q) <= cap // 2:
            lookup = np.full(n * o, -1, dtype=np.int32)
            lookup[selected] = np.arange(len(selected))
            flat = leg.reshape(n * o, q)
            try:
                self.lookup = xp.asarray(lookup)
                self.rect = flat[xp.asarray(selected)] @ flat.T
            except MemoryError:
                warnings.warn("Active-pair Gram unavailable, gathering DF rows", RuntimeWarning)
            if self.rect is not None:
                require_finite(xp, self.rect)

    @property
    def nbytes(self):
        return self.leg.nbytes + (0 if self.rect is None else self.rect.nbytes + self.lookup.nbytes)

    def active(self):
        o = self.shape[1]
        z = self.leg[self.p : o, self.p :].reshape((o - self.p) ** 2, -1)
        return (z @ z.T).reshape((o - self.p,) * 4)

    def __getitem__(self, key):
        xp = self.xp
        n, o, _, _ = self.shape
        if not isinstance(key, tuple) or len(key) != 4:
            raise IndexError("four spatial indices required")
        if any(isinstance(i, slice) for i in key):
            # Virtual views preserve NumPy placement of mixed slice/array axes.
            idx = [
                xp.broadcast_to(xp.arange(dim).reshape((1,) * t + (dim,) + (1,) * (3 - t)), self.shape)[key]
                for t, dim in enumerate(self.shape)
            ]
        else:
            idx = key
        i, j, u, v = idx
        left, right = xp.asarray(i * o + j), xp.asarray(u * o + v)
        if self.rect is not None:
            a, b = self.lookup[left], self.lookup[right]
            if bool((a >= 0).all()):
                return self.rect[a, right]
            if bool((b >= 0).all()):
                return self.rect[b, left]
            if bool(((a >= 0) | (b >= 0)).all()):
                return self.rect[xp.maximum(a, b), xp.where(a >= b, right, left)]
        # General sparse gather. 2h2p uses virtual slabs in closed_pair() instead.
        left, right = xp.broadcast_arrays(left, right)
        q = self.leg.shape[2]
        z = self.leg.reshape(n * o, q)
        out = xp.empty(left.size, dtype=z.dtype)
        step = max(1, self.cap // (32 * q))
        l, r = left.ravel(), right.ravel()
        for start in range(0, out.size, step):
            sl = slice(start, start + step)
            out[sl] = xp.sum(z[l[sl]] * z[r[sl]], axis=1)
        return out.reshape(left.shape)


@lru_cache(maxsize=1)
def _kernel(xp):
    return xp.RawKernel(Path(__file__).with_name("pair.cu").read_text(), "sum_pair")


def _reduce(xp, direct, exchange, left, right, s, fused):
    if fused:
        blocks = min(4096, (direct.size + 255) // 256)
        out = xp.empty((blocks, 4), dtype=xp.float64)
        strides = tuple(np.int64(t // 8) for t in direct.strides + exchange.strides)
        _kernel(xp)(
            (blocks,),
            (256,),
            (
                direct,
                exchange,
                left,
                right,
                np.int64(direct.size),
                np.int32(left.shape[1]),
                np.int32(right.shape[0]),
                np.float64(s),
                *strides,
                out,
            ),
        )
        return out.sum(axis=0)
    delta = left[:, :, None, None] + right[None, None, :, :]
    w = direct * (2 * direct - exchange)
    x = -s * delta * delta
    y = -xp.expm1(x) / xp.where(delta == 0.0, 1.0, delta)
    return xp.stack(((w * y).sum(), w.sum(), (w * xp.exp(x)).sum(), (w * y * y).sum()))


def _pair_sum(g, gaps, p, o, s, xp, width, fused, mm=matmul):
    out = xp.zeros(4)
    nv = len(gaps)
    for i in range(0, nv, width):
        il = slice(i + o, min(i + width, nv) + o)
        factor = isinstance(g, DFFactors)
        # A product of real DF factors has exact pair-interchange symmetry.
        # Keep the full two-sided expression for supplied dense integrals.
        if factor:
            lhs = xp.ascontiguousarray(g.leg[il, :p]).reshape(-1, g.leg.shape[2])
        for j in range(i if factor else 0, nv, width):
            jl = slice(j + o, min(j + width, nv) + o)
            if factor:
                rhs = lhs if i == j else xp.ascontiguousarray(g.leg[jl, :p]).reshape(-1, g.leg.shape[2])
                # Put the fixed panel on the right for adapters that cache
                # its checked encoding. The final narrow tile needs no cache.
                if mm is matmul:
                    tile = lhs @ rhs.T
                else:
                    tile = mm(rhs, lhs.T).T
                block = tile.reshape(il.stop - il.start, p, jl.stop - jl.start, p)
                del tile
                exchange = block.transpose(0, 3, 2, 1)
            else:
                block = g[il, :p, jl, :p]
                exchange = g[jl, :p, il, :p].transpose(2, 1, 0, 3)
            scale = 2 if factor and i != j else 1
            out += scale * _reduce(xp, block, exchange, gaps[i : i + width], gaps[j : j + width], s, fused)
            del block, exchange
            if factor:
                del rhs
    return out


def closed_pair(g, eps, p, a, m, s, xp, max_mib, *, profile=None, mm=matmul, panel_rows=None,
                on_device=False):
    """Sum damped 2h2p contributions in virtual tiles.

    The input s is the exponent in (1-exp(-s*gap**2))/gap, with positive
    particle-minus-hole gaps. Each caller chooses its own physical s.
    Return the scalar times the model identity and the three diagnostics
    on the host by default. on_device retains both on the current backend.
    Only the DF representation shares transposed tiles.
    """
    o, n = p + a, len(eps)
    if not 0 <= p < o <= n or m < 1 or not 0 < s < np.inf or g.shape != (n, o, n, o) or g.dtype != np.float64:
        raise ValueError("invalid spatial dimensions or pair parameters")
    if not p or o == n:
        if profile is not None:
            profile.update(pair_device="empty", pair_width=0, pair_tiles=0)
        dest = xp if on_device else np
        return dest.zeros((m, m)), dest.zeros(3)
    gaps = xp.ascontiguousarray(xp.asarray(eps[o:, None] - eps[None, :p], dtype=xp.float64))
    cap = workspace_bytes(xp, max_mib)
    fused = xp is not np
    retries = 0
    while True:
        # Two factor panels and the square tile plus reduction scratch.
        q = g.leg.shape[2] if isinstance(g, DFFactors) else 0
        unit = 2 if fused else 10
        width = min(n - o, (isqrt(q * q + unit * (cap // 8)) - q) // (unit * p))
        if panel_rows is not None and isinstance(g, DFFactors):
            # Keep triangular work sharing even when the entire square fits.
            # Balance the last panel without exceeding the workspace bound.
            width = min(width, max(1, panel_rows//p))
            if width:
                count = (n-o+width-1)//width
                width = (n-o+count-1)//count
        if width < 1:
            raise MemoryError("insufficient workspace for a virtual pair")
        try:
            v = _pair_sum(g, gaps, p, o, s, xp, width, fused, mm)
            break
        except MemoryError:
            if width == 1:
                raise
            cap //= 2
            retries += 1
        except Exception as err:
            if not fused or not isinstance(err, xp.cuda.compiler.CompileException):
                raise
            warnings.warn(f"2h2p CUDA compilation failed, using array reduction: {err}", RuntimeWarning)
            fused = False
            retries += 1
    if not on_device:
        v = as_host(xp, v)
    require_finite(xp if on_device else np, v)
    if profile is not None:
        tiles = (n - o + width - 1) // width
        count = tiles * (tiles + 1) // 2 if isinstance(g, DFFactors) else tiles ** 2
        profile.update(
            pair_device="cpu" if xp is np else ("cuda_fused" if fused else "cuda_array"),
            pair_width=int(width),
            pair_tiles=int(count),
            pair_retries=retries,
        )
    return -(xp if on_device else np).eye(m) * v[0], m * v[1:]
