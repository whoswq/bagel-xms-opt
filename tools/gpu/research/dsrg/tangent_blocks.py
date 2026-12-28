# SPDX-License-Identifier: GPL-3.0-or-later
"""Analytic first variations of the spin-free amplitudes in a fixed MO frame."""

from functools import lru_cache

import numpy as np

from .solver import Blocks, _flow


def _exprel(x):
    """expm1(x)/x with the removable singularity filled in."""
    return np.divide(np.expm1(x), x, out=np.ones_like(x), where=x != 0.)


_DIVIDED_EXPR = """
        const bool swap = fabs(x) < fabs(y);
        const double big = swap ? y : x, small = swap ? x : y;
        const double u = -s*small*small;
        const double w = -s*fabs((x+y)*(x-y));
        dz = -s*(x+y)*exp(u)*(w == 0. ? 1. : expm1(w)/w);
        dr = s*big*big == 0. ? s :
             (-dz-s*small*(u == 0. ? 1. : expm1(u)/u))/big;
        """


@lru_cache(maxsize=1)
def _cuda_divided(xp):
    """Same scalar identity as _divided, fused across the spectator panel."""
    return xp.ElementwiseKernel(
        "float64 x, float64 y, float64 s", "float64 dr, float64 dz",
        _DIVIDED_EXPR, "dsrg_divided")


def _divided(x, y, s, xp=np):
    """First divided differences of r=(1-z)/d and z=exp(-s*d**2).

    Evaluate the exponential from the less damped endpoint. The product
    identity d*r(d)=1-z(d) then gives the r difference using the larger
    endpoint as divisor. No eigenvalue separation is inverted.
    """
    if xp is not np:
        return _cuda_divided(xp)(x, y, s)
    swap = np.abs(x) < np.abs(y)
    big, small = np.where(swap, y, x), np.where(swap, x, y)
    u = -s*small*small
    dz = -s*(x+y)*np.exp(u)*_exprel(-s*np.abs((x+y)*(x-y)))
    # The derivative is also indistinguishable from s if s*d^2
    # underflows, even when d is a nonzero subnormal.
    dr = np.divide(-dz-s*small*_exprel(u), big,
                   out=np.full_like(dz, s), where=s*big*big != 0.)
    return dr, dz


def _frechet(key, delta, v, df, s):
    """Apply the Fréchet derivative of each damping map to a fixed vector.

    The gap operator is F_i - F_a (+ F_j - F_b) on distinct tensor
    factors. Its variation only connects elements differing in one index.
    Process spectator rows in batches to avoid a full operator matrix.
    """
    dr, dz = np.zeros_like(v), np.zeros_like(v)
    if not v.size or s == 0.:
        return dr, dz
    for axis, space in enumerate(key):
        direction = df[space] if axis % 2 == 0 else -df[space]
        if not np.any(direction):
            continue
        n = len(direction)
        shape = np.moveaxis(v, axis, -1).shape
        x = np.moveaxis(delta, axis, -1).reshape(-1, n)
        y = np.moveaxis(v, axis, -1).reshape(-1, n)
        step = max(1, (1 << 17)//(n*n))
        rr, zz = np.empty_like(y), np.empty_like(y)
        for i in range(0, len(x), step):
            sl = slice(i, i+step)
            r, z = _divided(x[sl, :, None], x[sl, None, :], s)
            rr[sl] = np.einsum("bij,ij,bj->bi", r, direction, y[sl])
            zz[sl] = np.einsum("bij,ij,bj->bi", z, direction, y[sl])
        dr += np.moveaxis(rr.reshape(shape), -1, axis)
        dz += np.moveaxis(zz.reshape(shape), -1, axis)
    return dr, dz


def _screen(t, key):
    def block(k):
        return t[k] if k in t else t[k[2:]+k[:2]].transpose(2, 3, 0, 1)

    i, j = key
    return block(key+"uu") - 0.5*block(i+"uu"+j).swapaxes(1, 3)


def amplitudes(leg, dleg, eps, f, df, gamma, dgamma, p, a, s, keys):
    """Return M, T, dM, dT in the index order of solver.Blocks.amplitudes.

    The reference MO frame diagonalizes the three Fock blocks at the
    center. All tangents, including df, are in this *fixed* frame.
    Derivatives of the semicanonical transformations are supplied entirely
    by the matrix functions, including within any degenerate subspace.
    """
    inputs = (leg, dleg, eps, f, df, gamma, dgamma)
    if any(np.iscomplexobj(x) for x in inputs):
        raise ValueError("expected real semicanonical inputs and tangents")
    leg, dleg, eps, f, df, gamma, dgamma = (np.asarray(x, dtype=np.float64) for x in inputs)
    n = len(eps)
    if (eps.ndim != 1 or f.shape != (n, n) or f.shape != df.shape or
            leg.ndim != 3 or leg.shape != dleg.shape or leg.shape[0] != n or
            leg.shape[1] < p+a or gamma.shape != (a, a) or gamma.shape != dgamma.shape or
            p < 0 or a < 1 or p+a > n or not 0. <= s < np.inf):
        raise ValueError("inconsistent tangent dimensions or flow parameter")
    sl = {"c": slice(p), "u": slice(p, p+a), "v": slice(p+a, None)}
    for t in sl.values():
        if not np.allclose(f[t, t], np.diag(eps[t]), rtol=1.e-12, atol=1.e-10):
            raise ValueError("expected a semicanonical center")
    blocks = Blocks(np, leg, f, eps, p, a, gamma, s)
    tangent = Blocks(np, dleg, df, eps, p, a, dgamma, s)
    directions = {k: df[t, t] for k, t in sl.items()}
    requested = tuple(dict.fromkeys(keys))
    # A single excitation also needs its direct and exchange doubles.
    all_keys = list(requested)
    for k in requested:
        if len(k) == 2:
            for b in (k+"uu", k[0]+"uu"+k[1]):
                if b not in all_keys and b[2:]+b[:2] not in all_keys:
                    all_keys.append(b)
    M, T = blocks.amplitudes(all_keys)
    dM, dT = {}, {}
    for k in all_keys:
        if len(k) != 4:
            continue
        left, right = k[:2], k[2:]
        delta = blocks.gap[left][:, :, None, None] + blocks.gap[right]
        r, z = _flow(np, delta, s)
        # M2=(1+z)V, with 1 <= 1+z <= 2, so the central DF product is reused.
        v = M[k]/(1.+z)
        dv = (np.tensordot(tangent.b[left], blocks.b[right], axes=(-1, -1))
              + np.tensordot(blocks.b[left], tangent.b[right], axes=(-1, -1)))
        dr, dz = _frechet(k, delta, v, directions, s)
        dM[k], dT[k] = (1.+z)*dv + dz, r*dv + dr

    def contract(x, y):
        return np.einsum("iauv,uv->ia", x, y)

    # The active spectator is [F_uu, gamma]. Replacing dF_uu by its
    # diagonal would lose the off-diagonal response even at exact ties.
    active = directions["u"]
    comm = gamma*blocks.gap["uu"]
    dcomm = dgamma*blocks.gap["uu"] + active @ gamma - gamma @ active
    for k in requested:
        if len(k) != 2:
            continue
        u, du = _screen(T, k), _screen(dT, k)
        fe = blocks.f[k] - contract(u, comm)
        dfe = tangent.f[k] - contract(du, comm) - contract(u, dcomm)
        r, z = _flow(np, blocks.gap[k], s)
        dr, dz = _frechet(k, blocks.gap[k], fe, directions, s)
        dT[k] = r*dfe + dr - contract(du, gamma) - contract(u, dgamma)
        dM[k] = (tangent.f[k] + z*dfe + dz - contract(_screen(dM, k), gamma)
                 - contract(_screen(M, k), dgamma))
    return tuple({k: table[k] for k in requested} for table in (M, T, dM, dT))
