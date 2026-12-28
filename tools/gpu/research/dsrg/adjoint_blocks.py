# SPDX-License-Identifier: GPL-3.0-or-later
"""VJP of the spin-free first-order amplitudes in the fixed central MO frame."""

from functools import lru_cache
from math import prod

import numpy as np

from .solver import Blocks, _flow
from .tangent_blocks import _DIVIDED_EXPR, _divided, _screen


@lru_cache(1)
def _cuda_double(xp):
    """Recover the bare DF product and its adjoint together with the gap."""
    return xp.ElementwiseKernel(
        "float64 left, float64 right, float64 m, float64 bm, float64 bt, float64 s",
        "float64 d, float64 v, float64 bv", """
        d = left + right;
        const double x = -s*d*d, z = 1. + exp(x);
        const double r = d == 0. ? 0. : -expm1(x)/d;
        v = m/z;
        bv = z*bm + r*bt;
        """, "dsrg_double_pullback")


@lru_cache(1)
def _cuda_response(xp):
    """One exact divided-difference reduction per Fock matrix element."""
    return xp.RawKernel(r"""
    extern "C" __global__ void dsrg_response(
        const double *delta, const double *v, const double *bt, const double *bm,
        double *dest, int n, int width, int inner, int ld, double s, double sign) {
        int i = blockIdx.x/n, j = blockIdx.x%n, tid = threadIdx.x;
        double value = 0.;
        for (int k = tid; k < width; k += blockDim.x) {
            int a = (k/inner*n+i)*inner+k%inner, b = a+(j-i)*inner;
            double x = delta[a], y = delta[b], dr, dz;
    """ + _DIVIDED_EXPR + r"""
            value += (dr*bt[a]+dz*bm[a])*v[b];
        }
        __shared__ double sums[128];
        sums[tid] = value;
        __syncthreads();
        for (int step = blockDim.x/2; step > 0; step >>= 1) {
            if (tid < step) sums[tid] += sums[tid+step];
            __syncthreads();
        }
        if (tid == 0) dest[i*ld+j] += sign*sums[0];
    }""", "dsrg_response")


def _unfold(xp, x, axis):
    return xp.moveaxis(x, axis, 0).reshape(x.shape[axis], -1)


def _screen_add(table, key, bar):
    """Adjoint of the direct and exchange active spectator in _screen."""
    for k, x in ((key+"uu", bar), (key[0]+"uu"+key[1], -.5*bar.swapaxes(1, 3))):
        if k not in table:
            k, x = k[2:]+k[:2], x.transpose(2, 3, 0, 1)
        table[k] += x


class _Spectrum:
    """One orbital block shared by all axes, excitation sectors and seeds."""

    def __init__(self, xp, eps):
        self.xp = xp
        delta = eps[:, None]-eps
        scale = xp.maximum(1., xp.maximum(abs(eps[:, None]), abs(eps)))
        self.close = abs(delta) <= .01*scale
        self.far = xp.where(self.close, 0., 1./xp.where(self.close, 1., delta))
        self.indices = None

    def pairs(self):
        if self.indices is None:
            self.indices = self.xp.nonzero(self.close)
        return self.indices

    def direct(self, dest, axis, delta, v, br, bz, s, scale, chunk):
        """Stable divided differences for all diagonal and near-tied entries."""
        xp = self.xp
        x, y, r = (_unfold(xp, t, axis) for t in (delta, v, br))
        z = _unfold(xp, bz, axis) if bz is not None else None
        ii, jj = self.pairs()
        count, width = len(ii), x.shape[1]
        # Bound both spectator columns and the number of near-tied pairs.
        rows = min(count, max(chunk//width, min(chunk, 64)))
        for first in range(0, count, rows):
            i, j = ii[first:first+rows], jj[first:first+rows]
            step = chunk//len(i)
            out = xp.zeros(len(i), dtype=xp.float64)
            for col in range(0, width, step):
                t = slice(col, col+step)
                dr, dz = _divided(x[i, t], x[j, t], s, xp)
                u = dr*r[i, t]
                if z is not None:
                    u += dz*z[i, t]
                out += (u*y[j, t]).sum(axis=1)
            dest[i, j] += scale*out

    def pull(self, dest, axis, delta, v, m, t, bv, bm, bt, s, chunk):
        """Contract first, then take the quotient on separated entries.

        For a fixed spectator row the denominator difference is just
        +/- (eps_i-eps_j). The sign cancels the hole/particle sign of dF.
        The constant part of M2 cancels between the first two products.
        """
        n, xp = v.shape[axis], self.xp
        # Small responses are dominated by the launches for the gathers,
        # three GEMMs and scatter. For bounded work evaluate *all* pairs
        # directly. Large tensors retain the factored and panelled path.
        if (xp is not np and n*v.size <= 1 << 23 and v.size//n <= 1 << 17
                and all(t.flags.c_contiguous and t.dtype == np.float64
                        for t in (delta, v, bt, bm))):
            dims = (n, v.size//n, prod(v.shape[axis+1:]), dest.strides[0]//8)
            args = (delta, v, bt, bm, dest, *map(np.int32, dims), np.float64(s),
                    np.float64((-1)**axis))
            try:
                _cuda_response(xp)((n*n,), (32 if v.size//n <= 32 else 128,), args)
                return
            except xp.cuda.compiler.CompileException:
                pass
        if len(self.pairs()[0]) != self.far.size:
            def cross(l, r):
                return _unfold(self.xp, l, axis) @ _unfold(self.xp, r, axis).T

            h = cross(bv, v) - cross(bm, m) - cross(bt, t)
            dest += h*self.far
        self.direct(dest, axis, delta, v, bt, bm, s, (-1)**axis, chunk)


class AmplitudeAdjoint:
    """Accumulate a scalar seed through the coefficients of solver.Blocks.

    Arrays have the shapes of Blocks' input leg, semicanonical Fock matrix
    and ensemble 1-RDM. The input frame is held fixed. Off-diagonal Fock
    response within each orbital class is included analytically. cap is a
    workspace in bytes, separate from retained inputs, outputs and caches.
    """

    def __init__(self, xp, leg, eps, f, gamma, p, a, s, cap, blocks=None):
        n = len(eps)
        if (leg.ndim != 3 or leg.shape[0] != n or leg.shape[1] < p+a or not leg.shape[2]
                or eps.shape != (n,) or f.shape != (n, n) or gamma.shape != (a, a)
                or p < 0 or a < 1 or p+a > n or not 0. <= s < np.inf):
            raise ValueError("invalid semicanonical dimensions or flow parameter")
        if any(x.dtype != np.float64 for x in (leg, eps, f, gamma)):
            raise ValueError("amplitude adjoints require real FP64 inputs")
        self.xp, self.s = xp, s
        self.sl = dict(c=slice(p), u=slice(p, p+a), v=slice(p+a, None))
        self.blocks = blocks if blocks is not None else Blocks(xp, leg, f, eps, p, a, gamma, s)
        if (self.blocks.xp is not xp or self.blocks.s != s or
                self.blocks.b["cv"].shape != (p, n-p-a, leg.shape[2])):
            raise ValueError("incompatible semicanonical block cache")
        self.spectrum = {k: _Spectrum(xp, eps[t]) for k, t in self.sl.items()}
        self.shapes = leg.shape, f.shape, gamma.shape
        self.room = int(cap)//8
        if self.room < 96:
            raise MemoryError("insufficient workspace for a divided difference")
        # Keep the near-pair scratch within a quarter of the workspace.
        # CUDA fuses both divided differences and needs fewer temporaries.
        self.chunk = min(self.room//96, 1 << 17) if xp is np else min(self.room//48, 1 << 21)
        self._pair = None
        self.pair_width = 0
        self.zero()

    def zero(self):
        """Start a new seed, retaining stationary DF blocks and the pair pullback."""
        self.leg, self.f, self.gamma = (self.xp.zeros(shape, dtype=self.xp.float64)
                                      for shape in self.shapes)

    def result(self):
        """The Fock tangent is symmetric. Both other inputs retain all entries."""
        return self.leg, .5*(self.f+self.f.T), self.gamma

    def _response(self, key, delta, v, m, t, bv, bm, bt):
        if self.s and v.size:
            for axis, tag in enumerate(key):
                sl = self.sl[tag]
                self.spectrum[tag].pull(self.f[sl, sl], axis, delta, v,
                                        m, t, bv, bm, bt, self.s, self.chunk)

    def _single(self, key, M, T, bm, bt):
        xp, b = self.xp, self.blocks
        i, j = key
        u = self.sl["u"]
        delta, g = b.gap[key], b.gamma
        comm = g*b.gap["uu"]
        sm, st = _screen(M, key), _screen(T, key)
        fe = b.f[key] - (st.reshape(-1, g.size) @ comm.ravel()).reshape(delta.shape)
        r, z = _flow(xp, delta, self.s)
        bfe = r*bt[key] + z*bm[key]
        self._response(key, delta, fe, z*fe, r*fe, bfe, bm[key], bt[key])
        self.f[self.sl[i], self.sl[j]] += bm[key]+bfe

        def trace(left, right):
            return (left.ravel() @ right.reshape(-1, g.size)).reshape(g.shape)

        # Pull back both F_uu gamma - gamma F_uu and the conversion from
        # ensemble-normal to bare operators, including the exchange terms.
        bc = -trace(bfe, st)
        self.f[u, u] += bc @ g.T - g.T @ bc
        self.gamma += bc*b.gap["uu"] - trace(bm[key], sm) - trace(bt[key], st)
        _screen_add(bm, key, -bm[key][..., None, None]*g)
        _screen_add(bt, key, -bt[key][..., None, None]*g - bfe[..., None, None]*comm)

    def _double(self, key, M, T, bm, bt):
        xp, b = self.xp, self.blocks
        l, r = key[:2], key[2:]
        left_gap, right_gap = b.gap[l][:, :, None, None], b.gap[r]
        if xp is np:
            delta = left_gap + right_gap
            factor, z = _flow(xp, delta, self.s)
            z += 1.
            v = M[key]/z
            bv = z*bm[key] + factor*bt[key]
            del z, factor
        else:
            delta, v, bv = _cuda_double(xp)(left_gap, right_gap, M[key], bm[key], bt[key], self.s)
        self._response(key, delta, v, M[key], T[key], bv, bm[key], bt[key])
        del delta, v
        q = b.b[l].shape[2]
        left, right = (b.b[k].reshape(-1, q) for k in (l, r))
        w = bv.reshape(len(left), len(right))
        for k, vbar, other in ((l, w, right), (r, w.T, left)):
            i, j = k
            self.leg[self.sl[j], self.sl[i]] += (vbar @ other).reshape(b.b[k].shape).swapaxes(0, 1)

    def add(self, M, T, barM, barT):
        """Pull back one sector. Inputs and caller-owned seeds are read only."""
        if M.keys() != T.keys() or not (barM.keys() | barT.keys()) <= M.keys():
            raise ValueError("inconsistent sector keys")
        singles = [k for k in M if len(k) == 2]
        def seeds(table):
            out = {}
            for k in M:
                if k not in table:
                    out[k] = self.xp.zeros_like(M[k])
                elif M[k].shape != table[k].shape or T[k].shape != M[k].shape:
                    raise ValueError("inconsistent amplitude seed shape")
                else:
                    out[k] = table[k].copy() if singles and len(k) == 4 else table[k]
            return out
        bm, bt = seeds(barM), seeds(barT)
        for k in singles:
            self._single(k, M, T, bm, bt)
        for k in M:
            if len(k) == 4 and M[k].size:
                self._double(k, M, T, bm, bt)

    def _closed(self):
        """Pull back <2V-Vex, r_{2s}(L) V> by panels of the last virtual.

        Retaining both occupied axes keeps exchange local. The DF adjoint
        is 4 [r_{2s}(L)(2V-Vex)] B. Therefore the separated part of the
        Fock adjoint can be recovered from Bbar B.T without retaining V.
        """
        xp, b = self.xp, self.blocks
        B, gap = b.b["cv"], b.gap["cv"]
        p, nv, q = B.shape
        x = B.reshape(p*nv, q)
        size = self.room//2//(8*p*nv*p + p*q)
        if size < 1 or self.room < 8*max(q, nv*nv, p*p):
            raise MemoryError("insufficient workspace for one closed-pair panel")
        self.pair_width = width = min(nv, size)
        rows = min(len(x), self.room//(8*q))
        db = xp.zeros_like(x)
        dc = xp.zeros((p, p), dtype=xp.float64)
        dv = xp.zeros((nv, nv), dtype=xp.float64)
        for start in range(0, nv, width):
            t = slice(start, start+width)
            xb = xp.ascontiguousarray(B[:, t]).reshape(-1, q)
            v = (x @ xb.T).reshape(p, nv, p, -1)
            u = 2*v - v.swapaxes(0, 2)
            d = gap[:, :, None, None] + gap[:, t]
            for tag, axis, dest in (("c", 0, dc), ("v", 1, dv)):
                self.spectrum[tag].direct(dest, axis, d, v, u, None,
                                          2*self.s, 2*(-1)**axis, self.chunk)
            del v
            u *= _flow(xp, d, 2*self.s)[0]
            del d
            w = u.reshape(len(x), -1)
            for i in range(0, len(x), rows):
                db[i:i+rows] += w[i:i+rows] @ xb
            del w, u, xb
        db = db.reshape(B.shape)
        h = db.reshape(p, -1) @ B.reshape(p, -1).T
        dc += 2.*(h-h.T)*self.spectrum["c"].far
        h = xp.zeros_like(dv)
        step = max(1, self.room//(8*nv*nv))
        for i in range(0, p, step):
            h += (db[i:i+step] @ B[i:i+step].swapaxes(1, 2)).sum(axis=0)
        dv += 2.*(h-h.T)*self.spectrum["v"].far
        db *= 4.
        return db.swapaxes(0, 1), dc, dv

    def closed_pair(self, weight):
        """Add the scalar 2h2p seed. Its pullback is common to all roots."""
        c, v = self.sl["c"], self.sl["v"]
        if not weight or not self.s or not self.blocks.b["cv"].size:
            return
        if self._pair is None:
            self._pair = self._closed()
        for dest, source in zip((self.leg[v, c], self.f[c, c], self.f[v, v]), self._pair):
            if weight == 1.:
                dest += source
                continue
            # A repeated off-diagonal seed need not allocate another DF leg.
            rows = max(1, self.room//(4*(source.size//len(source))))
            for i in range(0, len(source), rows):
                dest[i:i+rows] += weight*source[i:i+rows]
