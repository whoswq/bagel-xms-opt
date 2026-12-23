"""Local overlap of two singlet CSF graphs with all inactive orbitals frozen.

The active and virtual gauges are transported exactly by orthogonal factors.
Mixing between these spaces is kept through first order, for nuclear central
differences. This is not a finite-separation many-electron overlap.
"""
from math import sqrt

import numpy as np
from scipy.linalg import expm, schur
from scipy.sparse.linalg import expm_multiply

from . import graph
from .sigma import Map
import warnings


def _polar(m):
    u, s, vh = np.linalg.svd(m, full_matrices=False)
    if s[-1] <= np.sqrt(np.finfo(float).eps):
        raise ValueError("singular orbital overlap block")
    return u @ vh


def _rotation(q):
    """Write q = exp(k) diag(sign) with k real and skew-symmetric."""
    sign = np.where(q.diagonal() < 0.0, -1.0, 1.0)
    if np.linalg.det(q * sign) < 0.0:
        sign[np.argmin(abs(q.diagonal()))] *= -1.0
    # The real Schur form consists of plane rotations and scalar ±1 blocks.
    # The remaining -1 eigenvalues occur in pairs, giving pi rotations.
    t, u = schur(q * sign, output="real")
    k = np.zeros_like(t)
    negative = []
    i = 0
    while i < len(q):
        if i + 1 < len(q) and t[i + 1, i] != 0.0:
            k[i + 1, i] = np.arctan2(t[i + 1, i] - t[i, i + 1], t[i, i] + t[i + 1, i + 1])
            i += 2
        else:
            if t[i, i] < 0.0:
                negative.append(i)
            i += 1
    for i, j in zip(negative[::2], negative[1::2]):
        k[i, j] = np.pi
    k = u @ (k - k.T) @ u.T
    k = (k - k.T) * 0.5
    if np.linalg.norm(expm(k) * sign - q) > 1.0e-11:
        raise np.linalg.LinAlgError("active orbital rotation failed reconstruction")
    return k, sign


def _active(space, rotation, x, xp=np):
    """Apply the CSF representation in bounded panels along spectator axes."""
    k, sign = rotation
    phase = np.ones(len(space))
    for i in np.where(sign < 0.0)[0]:
        occ = graph.generator(space, space, i, i).diagonal()
        phase[occ == 1.0] *= -1.0
    pairs = [(i, j) for i in range(len(k)) for j in range(i) if k[i, j]]
    if not pairs:
        return xp.asarray(phase)[:, None] * x
    lower = sum(k[i, j] * graph.generator(space, space, i, j) for i, j in pairs)
    op = lower - lower.T
    if xp is not np:
        # The generator is skew, so |K| has matching row and column sums.
        # A short series is sufficient only for a local active rotation.
        norm = float(abs(op).sum(axis=1).max())
        if norm <= 0.5:
            bound = np.exp(norm) * norm
            order = 0
            while bound > 0.25 * np.finfo(float).eps:
                order += 1
                bound *= norm / (order + 1)
            action = Map(op.tocsr(), xp)
            out = xp.empty(x.shape, dtype=xp.float64)
            size = max(1, (64 << 20) // (8 * len(space)))
            for j in range(0, x.shape[1], size):
                part = slice(j, j + size)
                term = xp.asarray(phase)[:, None] * x[:, part]
                out[:, part] = term
                for degree in range(1, order + 1):
                    term = action(term) / degree
                    out[:, part] += term
            return out
        # Preserve scipy's scaling strategy for a large gauge change.
        x = xp.asnumpy(x)
    out = np.empty(x.shape, dtype=np.float64)
    width = max(1, (8 << 20) // (8 * len(space)))
    for start in range(0, x.shape[1], width):
        part = slice(start, start + width)
        out[:, part] = expm_multiply(op, phase[:, None] * x[:, part], traceA=0.0)
    return xp.asarray(out)


def _transport(right, spaces, qa, qv, xp=np):
    r0, r1, r2 = right
    s0, s1, s2 = spaces
    r = _rotation(qa)
    y0 = _active(s0, r, r0, xp)
    y1 = _active(s1, r, r1.reshape(len(s1), -1), xp).reshape(r1.shape)
    y1 = qv @ y1
    # Retained slot first in memory, free slot first in the GUGA tree.
    v = len(qv)
    y2 = (qv @ r2.reshape(v, -1)).reshape(r2.shape)
    y2 = xp.tensordot(y2, qv, axes=(2, 1)).transpose(1, 0, 3, 2)
    y2 = _active(s2, r, y2.reshape(len(s2), -1), xp)
    return y0, y1, y2.reshape(len(s2), v, v, 2).swapaxes(0, 1)


def _raise(left, right, gamma, hops, xp=np):
    """Contract <left|sum gamma_vt E_vt|right> through the two adjacent sectors."""
    _, l1, l2 = left
    r0, r1, _ = right
    single, double = hops
    a = gamma.shape[1]
    b = single(r0).reshape(a, -1, 2)
    out = xp.tensordot(l1, gamma, axes=(1, 0)).transpose(1, 2, 0).reshape(2, -1) @ b.reshape(-1, 2)
    # The old virtual is retained. The two equivalent ordered orientations
    # of the new physical pair together contribute 2 / sqrt(2).
    b = double(r1.reshape(len(r1), -1))
    g = xp.tensordot(l2, gamma, axes=(2, 0)).transpose(3, 1, 0, 2)
    return out + sqrt(2.0) * (g.reshape(-1, 2).T @ b.reshape(-1, 2))


def overlap(left, right, mo, a, ne, *, xp=np):
    """Return the 2x2 S0/S1 overlap through first order in interspace mixing.

    mo = <L|R> excludes the frozen core and orders active before virtual MOs.
    left and right are normalized (0h0p, 0h1p, 0h2p) arrays with shapes
    (d0,2), (d1,v,2), (v,d2,v,2). The last is the output of physical_pair,
    with its original normalization. Only the two graph columns are needed.
    """
    mo = np.asarray(mo)
    if (
        mo.ndim != 2
        or len(mo) <= a
        or mo.shape[1] != len(mo)
        or not np.isrealobj(mo)
        or not np.isfinite(mo).all()
    ):
        raise ValueError("expected a finite real cross-geometry MO overlap")
    mo = mo.astype(np.float64, copy=False)
    v = len(mo) - a
    s0, s1, s2 = spaces = tuple(graph.Space(a, ne - i, (1,) * i) for i in range(3))
    shapes = ((len(s0), 2), (len(s1), v, 2), (v, len(s2), v, 2))
    for columns in (left, right):
        if len(columns) != 3 or any(
            x.shape != shape or not np.isrealobj(x) for x, shape in zip(columns, shapes)
        ):
            raise ValueError("invalid 0h0p, 0h1p or physical 0h2p CSF columns")
    left = tuple(np.asarray(x, dtype=np.float64) for x in left)
    right = tuple(np.asarray(x, dtype=np.float64) for x in right)
    qa, qv = _polar(mo[:a, :a]), _polar(mo[a:, a:])
    gamma = (mo[a:, :a] @ qa.T - qv @ mo[:a, a:].T) * 0.5
    try:
        return _overlap(left, right, spaces, qa, qv, gamma, xp)
    except MemoryError:
        if xp is np:
            raise
        warnings.warn("insufficient device space for CSF overlap, retrying on CPU", RuntimeWarning)
    return _overlap(left, right, spaces, qa, qv, gamma, np)


def _overlap(left, right, spaces, qa, qv, gamma, xp):
    s0, s1, s2 = spaces
    a, ne = s0.a, s0.ne
    left = tuple(xp.asarray(x) for x in left)
    right = tuple(xp.asarray(x) for x in right)
    y = _transport(right, spaces, qa, xp.asarray(qv), xp)
    value = sum(l.reshape(-1, 2).T @ r.reshape(-1, 2) for l, r in zip(left, y))
    if np.any(gamma):
        hops = tuple(
            Map(
                graph.generators(dst, graph.Space(a, ne - i, (0,) + (1,) * i), [(a, j) for j in range(a)]), xp
            )
            for i, dst in enumerate((s1, s2))
        )
        gamma = xp.asarray(gamma)
        value += _raise(left, y, gamma, hops, xp) - _raise(y, left, gamma, hops, xp).T
    if xp is not np:
        value = xp.asnumpy(value)
    if not np.isfinite(value).all():
        raise ValueError("nonfinite CSF graph overlap")
    return value
