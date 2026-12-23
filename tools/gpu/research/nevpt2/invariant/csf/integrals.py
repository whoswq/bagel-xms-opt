"""Closed-core folding, common Dyall semicanonical frame and 2h2p in FP64.

Indices are spatial. The DF input contains whitened (Q, n, n) factors in
the full MO basis. Returned indices start after the frozen core.
"""
from functools import lru_cache
from math import isqrt
from pathlib import Path
import warnings

import numpy as np


def _host(xp, x):
    return xp.asnumpy(x) if xp is not np and isinstance(x, xp.ndarray) else x


def _budget(xp, max_mib):
    if not 0 < max_mib < np.inf:
        raise ValueError("finite positive workspace in MiB required")
    cap = int(max_mib * 2**20)
    if xp is not np:
        free, _ = xp.cuda.runtime.memGetInfo()
        cap = min(cap, int(0.8 * free))
    return cap


def _finite(xp, x):
    if not bool(xp.isfinite(x).all()):
        raise ValueError("non-finite integral or contraction")


def _df_fock(h, b, c, a, k, dm, xp, cap):
    """Stream B once. Keep only the occupied legs needed later."""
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


def _dense_fock(h, g, c, a, k, dm):
    _finite(np, g)
    sl = slice(c, c + a)
    fc = h + 2 * np.einsum("pqii->pq", g[:, :, :c, :c]) - np.einsum("piiq->pq", g[:, :c, :c, :])
    f = fc + np.einsum("pquv,vu->pq", g[:, :, sl, sl], dm)
    f -= 0.5 * np.einsum("puvq,vu->pq", g[:, sl, sl, :], dm)
    return fc, f[k:, k:]


class _Factors:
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
                _finite(xp, self.rect)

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
        # General sparse gather. 2h2p uses virtual slabs in pair() instead.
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


def active(g, p, a):
    """Active four-index tensor in spatial order."""
    if isinstance(g, _Factors):
        return g.active()
    return g[(slice(p, p + a),) * 4]


def prepare(h, eri, nclosed, nact, enuc, frozen, dm, xp, max_mib, *, profile=None):
    """Return fc, g on xp and eps, Ecore, rotation on the host.

    A streamed provider must expose shape and dtype and yield the requested
    whitened (Q-slice, n, n) slabs through ordinary slice indexing.
    """
    if (
        not all(np.isrealobj(x) for x in (h, dm, enuc))
        or not np.isfinite(enuc)
        or np.dtype(eri.dtype).kind not in "fiu"
    ):
        raise ValueError("real integrals, spin-free density and finite nuclear energy required")
    h, dm = (np.asarray(_host(xp, x), dtype=np.float64) for x in (h, dm))
    c, a, k = map(int, (nclosed, nact, frozen))
    if (
        (c, a, k) != (nclosed, nact, frozen)
        or h.ndim != 2
        or h.shape[0] != h.shape[1]
        or not (0 <= k <= c and 0 < a <= len(h) - c)
        or dm.shape != (a, a)
    ):
        raise ValueError("invalid core, active or frozen dimensions")
    for x in (h, dm):
        _finite(np, x)
        if not np.allclose(x, x.T, rtol=0, atol=1.0e-10):
            raise ValueError("non-Hermitian one-body operator or density")
    n, p, o = len(h) - k, c - k, c + a - k
    cap = _budget(xp, max_mib)
    df = len(eri.shape) == 3 and eri.shape[0] > 0 and eri.shape[1:] == h.shape
    if df:
        fc, f, leg = _df_fock(h, eri, c, a, k, dm, xp, cap)
        fc, f = _host(xp, fc), _host(xp, f)
    elif eri.shape == (len(h),) * 4:
        if 24 * (n * o) ** 2 > cap:
            raise MemoryError("dense MO transformation exceeds workspace")
        eri = np.asarray(_host(xp, eri), dtype=np.float64)
        fc, f = _dense_fock(h, eri, c, a, k, dm)
    else:
        raise ValueError("expected full MO DF or four-index integrals")
    _finite(np, fc)
    _finite(np, f)
    # Both frozen and correlated closed shells contribute to this scalar.
    ecore = float(enuc + np.trace(h[:c, :c] + fc[:c, :c]))
    _finite(np, ecore)
    rot, eps = np.eye(n), np.zeros(n)
    for block in (slice(p), slice(o, n)):
        eps[block], rot[block, block] = np.linalg.eigh(f[block, block])
    r = xp.asarray(rot)
    fc = r.T @ xp.asarray(fc[k:, k:]) @ r
    if df:
        q = eri.shape[0]
        leg = (r.T @ leg.reshape(n, -1)).reshape(n, o, q)
        leg = xp.ascontiguousarray(r[:o, :o].T @ leg)
        g = None
        if 8 * (n * o) ** 2 <= cap // 3:
            flat = leg.reshape(n * o, q)
            try:
                g = (flat @ flat.T).reshape(n, o, n, o)
            except MemoryError:
                warnings.warn("Full Gram unavailable, keeping DF factors", RuntimeWarning)
        if g is None:
            g = _Factors(leg, p, xp, cap)
    else:
        g = xp.asarray(eri[k:, k : c + a, k:, k : c + a])
        for mat in [r, r[:o, :o]] * 2:
            g = xp.tensordot(g, mat, axes=(0, 0))
    if not isinstance(g, _Factors):
        _finite(xp, g)
    if profile is not None:
        path = "full_gram" if df else "four_index"
        if isinstance(g, _Factors):
            path = "active_gram" if g.rect is not None else "df_gather"
        profile.update(
            gram=path,
            gram_bytes=int(g.nbytes),
            gram_device="cpu" if xp is np else "cuda",
            fock_device="cpu" if xp is np or not df else "cuda",
            frozen=k,
        )
    return fc, g, eps, ecore, rot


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


def _pair_sum(g, gaps, p, o, s, xp, width, fused):
    out = xp.zeros(4)
    nv = len(gaps)
    for i in range(0, nv, width):
        il = slice(i + o, min(i + width, nv) + o)
        factor = isinstance(g, _Factors)
        # A product of real DF factors has exact pair-interchange symmetry.
        # Keep the full two-sided expression for supplied dense integrals.
        if factor:
            lhs = xp.ascontiguousarray(g.leg[il, :p]).reshape(-1, g.leg.shape[2])
        for j in range(i if factor else 0, nv, width):
            jl = slice(j + o, min(j + width, nv) + o)
            if factor:
                rhs = lhs if i == j else xp.ascontiguousarray(g.leg[jl, :p]).reshape(-1, g.leg.shape[2])
                block = (lhs @ rhs.T).reshape(il.stop - il.start, p, jl.stop - jl.start, p)
                exchange = block.transpose(0, 3, 2, 1)
            else:
                block = g[il, :p, jl, :p]
                exchange = g[jl, :p, il, :p].transpose(2, 1, 0, 3)
            scale = 2 if factor and i != j else 1
            out += scale * _reduce(xp, block, exchange, gaps[i : i + width], gaps[j : j + width], s, fused)
            del block, exchange
            if factor:
                del rhs
    return _host(xp, out)


def pair(g, eps, p, a, m, s, xp, max_mib, *, profile=None):
    """Sum the damped closed-shell scalar and three diagnostics in tiles."""
    o, n = p + a, len(eps)
    if not 0 <= p < o <= n or m < 1 or not 0 < s < np.inf or g.shape != (n, o, n, o) or g.dtype != np.float64:
        raise ValueError("invalid spatial dimensions or pair parameters")
    if not p or o == n:
        if profile is not None:
            profile.update(pair_device="empty", pair_width=0, pair_tiles=0)
        return np.zeros((m, m)), np.zeros(3)
    gaps = xp.ascontiguousarray(xp.asarray(eps[o:, None] - eps[None, :p], dtype=xp.float64))
    cap = _budget(xp, max_mib)
    fused = xp is not np
    retries = 0
    while True:
        # Two factor panels and the square tile plus reduction scratch.
        q = g.leg.shape[2] if isinstance(g, _Factors) else 0
        unit = 2 if fused else 10
        width = min(n - o, (isqrt(q * q + unit * (cap // 8)) - q) // (unit * p))
        if width < 1:
            raise MemoryError("insufficient workspace for a virtual pair")
        try:
            v = _pair_sum(g, gaps, p, o, s, xp, width, fused)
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
    _finite(np, v)
    if profile is not None:
        tiles = (n - o + width - 1) // width
        count = tiles * (tiles + 1) // 2 if isinstance(g, _Factors) else tiles ** 2
        profile.update(
            pair_device="cpu" if xp is np else ("cuda_fused" if fused else "cuda_array"),
            pair_width=int(width),
            pair_tiles=int(count),
            pair_retries=retries,
        )
    return -np.eye(m) * v[0], m * v[1:]
