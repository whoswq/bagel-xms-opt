# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent semicanonical response checks, including exact degeneracies."""
import unittest

import numpy as np
from scipy.linalg import expm_frechet

from .codegen import program
from .solver import Blocks
from .tangent_blocks import _divided, _frechet, amplitudes


KEYS = sorted({k for terms in program().values() for t in terms for k in (t.left, t.right)})


def case():
    rng = np.random.default_rng(730)
    p, a = 2, 3
    # All three blocks contain ties, including ties between different blocks.
    eps = np.array([-.5, -.5, -.5, .25, .25, .25, .25, .75])
    n = len(eps)
    sl = {"c": slice(p), "u": slice(p, p+a), "v": slice(p+a, None)}

    def symmetric(m):
        x = rng.normal(size=(m, m))
        return .15*(x+x.T)

    def leg():
        return np.stack([symmetric(n) for _ in range(5)], axis=-1)[:, :p+a]

    f = symmetric(n)
    for t in sl.values():
        f[t, t] = np.diag(eps[t])
    return (leg(), leg(), eps, f, symmetric(n), symmetric(a), symmetric(a), p, a, .5), sl


def apply(x, mat, axis):
    return np.moveaxis(np.tensordot(mat, x, axes=(1, axis)), 0, axis)


def rediagonalized(args, sl, t):
    """Recompute the perturbed amplitudes and bring all axes back."""
    leg, dleg, _, f, df, g, dg, p, a, s = args
    f = f+t*df
    q = np.zeros_like(f)
    eps = np.zeros(len(f))
    for b in sl.values():
        eps[b], q[b, b] = np.linalg.eigh(f[b, b])
    u = q[sl["u"], sl["u"]]
    b = apply(apply(leg+t*dleg, q.T, 0), q[:p+a, :p+a].T, 1)
    vals = Blocks(np, b, q.T @ f @ q, eps, p, a, u.T @ (g+t*dg) @ u, s).amplitudes(KEYS)
    for table in vals:
        for key in KEYS:
            for i, k in enumerate(key):
                table[key] = apply(table[key], q[sl[k], sl[k]], i)
    return vals


class TestAmplitudeResponse(unittest.TestCase):
    def test_repeated(self):
        s = .67
        d = np.array([0., -1.e-200, 1.e-14, -.5, 3., 1.e2])
        dr, dz = _divided(d, np.nextafter(d, 1.), s)
        dd = d[3:]
        # r'(0)=s and z'(0)=0. Nonzero tied endpoints use exact derivatives.
        q = np.exp(-s*dd**2)
        np.testing.assert_allclose(dr[:3], s, atol=2.e-15, rtol=0.)
        np.testing.assert_allclose(dr[3:], 2*s*q-(1.-q)/dd**2, atol=2.e-15, rtol=0.)
        np.testing.assert_allclose(dz, -2*s*d*np.exp(-s*d*d), atol=2.e-15, rtol=0.)

    def test_exponential(self):
        """Lift r(L) to the top right block of a larger matrix exponential."""
        args, sl = case()
        _, _, eps, _, df, _, _, _, _, s = args
        x, y = sl["c"], sl["u"]
        d = eps[x, None]-eps[None, y]
        v = np.arange(6.).reshape(2, 3)
        dr, dz = _frechet("cu", d, v, {k: df[t, t] for k, t in sl.items()}, s)
        l = np.diag(d.ravel())
        dl = np.kron(df[x, x], np.eye(3))-np.kron(np.eye(2), df[y, y])
        zero = np.zeros_like(l)
        mat = np.block([[-l @ l, l], [zero, zero]])
        dot = np.block([[-dl @ l-l @ dl, dl], [zero, zero]])
        dexp = expm_frechet(s*mat, s*dot, compute_expm=False)
        np.testing.assert_allclose(dr.ravel(), dexp[:6, 6:] @ v.ravel(), atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(dz.ravel(), dexp[:6, :6] @ v.ravel(), atol=1.e-14, rtol=0.)

    def test_all_sectors(self):
        args, sl = case()
        out = amplitudes(*args, KEYS)
        h = 2.e-4
        plus, minus, half, neg = [rediagonalized(args, sl, t) for t in (h, -h, h/2, -h/2)]
        origin = rediagonalized(args, sl, 0.)
        for key in KEYS:
            only = amplitudes(*args, [key])
            for i in range(2):
                np.testing.assert_allclose(out[i][key], origin[i][key], atol=1.e-14, rtol=0.)
                tangent = (8*(half[i][key]-neg[i][key])-(plus[i][key]-minus[i][key]))/(6*h)
                np.testing.assert_allclose(out[i+2][key], tangent, atol=1.e-10, rtol=0., err_msg=key)
                np.testing.assert_allclose(only[i+2][key], out[i+2][key], atol=1.e-14, rtol=0.)

    def test_basis_rotation(self):
        args, sl = case()
        leg, _, eps, f, _, g, _, p, a, s = args
        k = np.zeros_like(f)
        for t in sl.values():
            w = np.triu(np.ones_like(f[t, t]), 1)
            k[t, t] = w-w.T
        dleg = apply(leg, -k, 0)+apply(leg, -k[:p+a, :p+a], 1)
        u = k[sl["u"], sl["u"]]
        for flow in (0., s):
            out = amplitudes(leg, dleg, eps, f, f @ k-k @ f, g, g @ u-u @ g, p, a, flow, KEYS)
            for key in KEYS:
                for i in range(2):
                    target = sum(apply(out[i][key], -k[sl[x], sl[x]], j) for j, x in enumerate(key))
                    np.testing.assert_allclose(out[i+2][key], target, atol=1.e-14, rtol=0.)


if __name__ == "__main__":
    unittest.main()
