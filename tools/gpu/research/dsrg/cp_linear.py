# SPDX-License-Identifier: GPL-3.0-or-later
"""Factorizations for the coupled orbital and CI response in a parallel frame."""
import numpy as np
from scipy import linalg


class Dense:
    """Full reference factorization, also used for unsafe CI elimination."""
    def __init__(self, xp, a, b, h, e, info):
        self.xp = xp
        n, m = len(a), len(e)
        size = n + m*len(h)
        self.matrix = mat = xp.empty((size, size))
        mat[:n, :n] = a
        if len(h):
            mat[:n, n:] = b
            mat[n:, :n] = b.T
            mat[n:, n:] = (2/m)*(xp.kron(h, xp.eye(m))-xp.kron(xp.eye(len(h)), e.T))
        info.update(factorization="dense", factor_order=size, min_singular_value=None)
        if not size:
            return
        if xp is np:
            sv = linalg.svdvals(mat)
            low, high = sv[-1], sv[0]
        else:
            self.eigen, self.basis = xp.linalg.eigh((mat+mat.T)*.5)
            sv = xp.abs(self.eigen)
            low, high = float(sv.min()), float(sv.max())
        if not low > 1.e-10*max(1., high):
            raise ValueError("singular coupled orbital/CI response")
        if xp is np:
            self.lu = linalg.lu_factor(mat)
        info['min_singular_value'] = float(low)

    def action(self, x, transpose=False):
        return (self.matrix.T if transpose else self.matrix) @ x

    def solve(self, y, transpose=False):
        if self.xp is np:
            return linalg.lu_solve(self.lu, y, trans=int(transpose))
        return self.basis @ ((self.basis.T @ y)/self.eigen[:, None])


class _UnsafeElimination(Exception):
    pass


class Schur:
    """Eliminate the CSF complement via its small Sylvester equation.

    H = [[A,B],[B.T,D]], where D(X) = (2/m)(hX-Xe) and X is stored
    in row-major order. Only the orbital Schur complement is factorized
    at its full dimension. No denominators within the model space.
    """
    def __init__(self, xp, a, b, h, e, info):
        self.xp = xp
        self.a, self.b, self.h, self.e = a, b, h, e
        self.n, self.r, self.m = len(a), len(h), len(e)
        outside, self.u = xp.linalg.eigh(.5*(h+h.T))
        inside, self.v = xp.linalg.eigh(.5*(e+e.T))
        self.gap = (2/len(e))*(outside[:, None]-inside)
        dmin = float(xp.abs(self.gap).min())
        dmax = float(xp.abs(self.gap).max())
        if not dmin > 1.e-10*max(1., dmax):
            raise _UnsafeElimination("unresolved external CI separation")
        self.c = self._inverse(b.T)
        s = a - b @ self.c
        self.w, self.rotation = xp.linalg.eigh(.5*(s+s.T))
        # ||H^-1|| <= (1+||D^-1 B.T||^2)/sigma_min(S) + 1/sigma_min(D).
        # Use conservative bounds for the full matrix, even when S is small.
        smin = float(xp.abs(self.w).min())
        high = max(float(xp.linalg.norm(a)), dmax) + float(xp.linalg.norm(b))
        low = smin/(1. + float(xp.linalg.norm(self.c))**2 + smin/dmin)
        if not low > 1.e-10*max(1., high):
            raise _UnsafeElimination("inconclusive full response condition bound")
        info.update(factorization="ci_schur", factor_order=len(a), ci_gap=dmin,
                    min_singular_value=None, singular_lower_bound=low,
                    singular_upper_bound=high)

    def _inverse(self, v):
        r, m = self.r, self.m
        t = (self.u.T @ v.reshape(r, -1)).reshape(r, m, -1)
        t = self.v @ ((self.v.T @ t)/self.gap[:, :, None])
        return (self.u @ t.reshape(r, -1)).reshape(v.shape)

    def solve(self, y, transpose=False):
        # Symmetric preconditioner. The residual uses the unsymmetrized
        # original blocks for the requested primal or adjoint equation.
        v = self._inverse(y[self.n:])
        rhs = y[:self.n]-self.b @ v
        x = self.rotation @ ((self.rotation.T @ rhs)/self.w[:, None])
        return self.xp.concatenate((x, v-self.c @ x), axis=0)

    def action(self, x, transpose=False):
        a, h, e = self.a, self.h, self.e
        if transpose:
            a, h, e = a.T, h.T, e.T
        o, ci = x[:self.n], x[self.n:]
        hx = h @ ci.reshape(self.r, -1)
        xe = e.T @ ci.reshape(self.r, self.m, -1)
        d = (2/self.m)*(hx.reshape(ci.shape)-xe.reshape(ci.shape))
        return self.xp.concatenate((a @ o + self.b @ ci, self.b.T @ o + d), axis=0)


def factor(xp, a, b, h, e, work):
    if work.eliminate:
        try:
            return Schur(xp, a, b, h, e, work.info)
        except _UnsafeElimination as err:
            work.info["factor_fallback"] = str(err)
            if not work.dense_fits:
                raise MemoryError("cannot fit dense CP fallback") from err
    return Dense(xp, a, b, h, e, work.info)
