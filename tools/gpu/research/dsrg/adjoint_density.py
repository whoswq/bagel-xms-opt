# SPDX-License-Identifier: GPL-3.0-or-later
"""Adjoint of spin-free transition densities and of the NO2B projection.

Use ordered GUGA generators also for the reverse sweep. No CSF-by-CSF matrix
or rank-three transition density for every root pair is required.
"""
from functools import lru_cache
import numpy as np

from .codegen import fold_plan
from .density import _kernel, fold


def contract_roots(x, seed):
    """Contract trailing bra,ket indices, preserving all orbital axes."""
    return (x.reshape(-1, seed.size) @ seed.ravel()).reshape(x.shape[:-2])


def _exchange(x):
    return x - .5*x.swapaxes(1, 3)


def _product(x, y):
    z = x[:, :, None, None] * y[None, None, :, :]
    return _exchange(z + z.transpose(2, 3, 0, 1))


def _pull_product(g, seed):
    """Adjoint of y -> exchange(g tensor y + y tensor g)."""
    x = _exchange(seed).reshape(g.size, g.size)
    return ((x+x.T) @ g.ravel()).reshape(g.shape)


@lru_cache(None)
def _inverse_fold():
    return tuple((tuple(np.argsort(axes)), factor) for axes, factor in fold_plan())


def project_pullback(P, w, seed, trace):
    """Return coefficient and density adjoints for a symmetric root seed."""
    xp = P.xp
    g, G = P.g, P.G
    one, two = contract_roots(P.one, seed), contract_roots(P.two, seed)
    coeff = {0: xp.asarray(trace), 1: one, 2: two}
    d1 = one-trace*g
    d2 = two-trace*G-_product(g, d1)
    a1 = xp.zeros_like(P.one)
    a2 = xp.zeros_like(P.two)
    if 1 in w:
        a1 += w[1][..., None, None]*seed
    if 2 in w:
        a2 += w[2][..., None, None]*seed
    if 3 in w:
        # K = fold(W3). Its transpose maps the two lower-order products
        # back to the rank-three coefficient in the generated Wick basis.
        dk = xp.outer(g, d2) + xp.outer(d1, G)
        dk = dk.reshape(P.three.shape)
        dw = trace*P.three
        for perm, factor in _inverse_fold():
            dw += factor*dk.transpose(perm)
        coeff[3] = dw
        k = fold(xp, w[3]).reshape(g.size, G.size)
        y = (g.ravel() @ k).reshape(G.shape)
        x = (k @ G.ravel()).reshape(g.shape)-_pull_product(g, y)
        bg = (k @ d2.ravel()).reshape(g.shape)-_pull_product(d1, y)-trace*x
        bG = (d1.ravel() @ k).reshape(G.shape)-trace*y
        sa = P.eye/len(P.eye)
        a1 += x[..., None, None]*seed + bg[..., None, None]*sa
        a2 += y[..., None, None]*seed + bG[..., None, None]*sa
    # The ensemble three-RDM adjoint, trace*w[3], is shared by all targets.
    return coeff, (a1, a2)


def _ordered(xp, three, a):
    """Pack E_i E_j plus [E_j,E_i] for the opposite order.

    For (pq) > (rs) the commutator contributes delta_qr E_ps -
    delta_sp E_rq. Neither a molecular symmetry nor pair-exchange
    symmetry of the coefficient itself is required.
    """
    k = a*a
    lower = xp.tril(three, -1).reshape(k, a, a, a, a)
    contact = (xp.einsum('upqqs->ups', lower)-xp.einsum('upqrp->urq', lower))
    i, j = xp.triu_indices(k)
    weights = (three+lower.reshape(three.shape).swapaxes(1, 2))[:, i, j]
    return i.astype(xp.int32), j.astype(xp.int32), weights, contact.reshape(k, k)


def _three_images(op, images, three, bar, room):
    xp, a, d, m = op.xp, op.a, op.d, images.shape[-1]
    k = a*a
    lhs, rhs, weights, contact = _ordered(xp, three, a)
    bar += contact @ images.reshape(k, -1)
    # Keep panel allocations bounded even if the entire device is free.
    width = max(1, min(room//3, (512 << 20)//8)//(d*m))
    kernel = _kernel("dsrg_ordered_pairs")
    for start in range(0, len(lhs), width):
        sl = slice(start, min(len(lhs), start+width))
        y = xp.empty((sl.stop-start, d*m))
        kernel(((y.size+255)//256,), (256,), (*op.op.csr, images, lhs[sl], rhs[sl], y,
                                              np.int32(d), np.int32(m), np.int32(len(y))))
        bar += weights[:, sl] @ y
        del y


def ci_pullback(op, ci, bar_one, bar_two, bar_three, cap):
    """Transpose E, EE and EEE transitions, including all contact terms.

    The two lower-order input adjoints are consumed. The ensemble average
    is traced only after accounting for the normal-ordering corrections.
    """
    xp, a, d, m = op.xp, op.a, len(ci), ci.shape[1]
    k = a*a
    room = cap//8 - (5*k*d*m + 5*k*k*m*m + 4*k**3)
    width = min(k, room//(3*k*d*m))
    if width < 1:
        raise MemoryError("one ordered GUGA adjoint panel exceeds the response workspace")
    eye = xp.eye(m)/m
    # First undo EEE -> Gamma3, then EE -> Gamma2. The third contraction
    # of EEE includes the single contact with two Kronecker deltas.
    b = bar_three
    if b is not None:
        b2 = (xp.einsum("pqqstu->pstu", b) + xp.einsum("pqrsqu->purs", b)
              + xp.einsum("pqrssu->pqru", b))
        bar_two -= b2[..., None, None]*eye
        bar_one -= xp.einsum("pqqssu->pu", b)[..., None, None]*eye
    bar_one -= xp.einsum("pqqsij->psij", bar_two)
    images = op.op(ci).reshape(a, a, d, m)
    # For G1, either CI factor can vary. E_pq^T = E_qp.
    g1 = bar_one + bar_one.transpose(1, 0, 3, 2)
    out = images.transpose(2, 0, 1, 3).reshape(d, -1) @ g1.transpose(0, 1, 3, 2).reshape(-1, m)
    # <E_pq E_rs> = (E_qp C)^T (E_rs C).
    z = bar_two.transpose(1, 0, 4, 2, 3, 5).reshape(k*m, k*m)
    flat = images.transpose(2, 0, 1, 3).reshape(d, k*m)
    dx = (flat @ (z+z.T)).reshape(d, a, a, m).transpose(1, 2, 0, 3)
    if b is None:
        return out + op.transpose_images(dx)
    # Transposing the raw EEE product reverses both the order of its three
    # generators and each ordered pair. Fold this second variation into
    # the first before launching any generator panels.
    three = ((b+b.transpose(5, 4, 3, 2, 1, 0))/m).swapaxes(0, 1).reshape(k, k, k)
    bar = xp.ascontiguousarray(dx).reshape(k, d*m)
    if xp is not np and room >= 3*k**3 + 3*k*d*m:
        _three_images(op, images, three, bar, room)
        return out + op.transpose_images(bar.reshape(a, a, d, m))
    for first in range(0, k, width):
        last = min(k, first+width)
        panel = xp.ascontiguousarray(flat[:, first*m:last*m])
        y = op.op(panel).reshape(k, d, last-first, m)
        l = three[:, :, first:last].reshape(k, -1)
        bar += l @ y.transpose(0, 2, 1, 3).reshape(-1, d*m)
        del panel, y
    return out + op.transpose_images(bar.reshape(a, a, d, m))
