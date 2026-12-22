"""Reverse one real ordered external class of analytic.pt.Surface."""
import numpy as np
from scipy.linalg import solve_triangular

from response import divided, herm, kernel


def _outer(left, right, axis, nodes=None, s=None):
    """Partial trace, optionally weighted by the first divided difference of f_s.

    The two vectors share all labels except the axis of the operator varied.
    Never assemble a matrix coupling the full set of external configurations.
    """

    def unfold(x):
        return np.moveaxis(x, axis, 0).reshape(x.shape[axis], -1)

    u, v = map(unfold, (left, right))
    if nodes is None:
        return u @ v.T
    x = unfold(nodes)
    n = len(x)
    out = np.zeros((n, n))
    # An isolated small denominator need not force dense divided differences
    # for other spectator configurations. In every fully separated fibre
    # f^[1](x,y) factors as -f(x)f(y) to binary64 accuracy.
    far = np.min(s * x**2, axis=0) >= 52.0
    if far.any():
        f = kernel(x[:, far], s)
        out -= (u[:, far] * f) @ (v[:, far] * f).T
        u, v, x = (a[:, ~far] for a in (u, v, x))
    width = x.shape[1]
    for i in range(0, n, 32):
        rows = slice(i, i + 32)
        step = max(1, 500000 // (32 * n))
        for t in range(0, width, step):
            cols = slice(t, t + step)
            diff = divided(x[rows, None, cols], x[None, :, cols], s)
            out[rows] += np.einsum('ijk,ik,jk->ij', diff, u[rows, cols], v[:, cols])
    return out


def _slots(ref, f_bar, holes, left, right, nodes=None):
    """Accumulate adjoints of a Kronecker sum in the spatial Fock matrix.

    First axes are hole then particle labels. Every other index is traced.
    """
    for i, hole in enumerate(holes):
        a = _outer(left, right, i, nodes, ref.s)
        if hole:
            f_bar[: ref.p, : ref.p] -= a.T
        else:
            f_bar[ref.o :, ref.o :] += a


def _spectrum(ref, sp, holes, weight, t_bar, f_bar):
    """Transpose of _Spectrum.direction for a correction and a lifted-vector seed."""
    # sp.raw = f(L) b in the spectral frame, T = -V sp.raw.
    w = -sp.v.T @ (t_bar + sp.basis @ weight)
    direct = w * sp.f
    b_bar = sp.t @ weight + sp.v @ direct
    if sp.rational:
        # f^[1](x,y) = -f(x) f(y) when the tail is below roundoff.
        left, right, nodes = -direct, sp.raw, None
    else:
        left, right, nodes = w, sp.b, sp.x
    d_bar = sp.v @ herm(_outer(left, right, 1, nodes, ref.s)) @ sp.v.T
    a_bar = -herm(_outer(left, right, 2, nodes, ref.s))
    shape = tuple(ref.p if h else ref.n - ref.o for h in holes) + sp.x.shape[1:]
    _slots(
        ref,
        f_bar,
        holes,
        left.reshape(shape),
        right.reshape(shape),
        None if nodes is None else nodes.reshape(shape),
    )
    return b_bar, herm(d_bar), a_bar


def _action(ref, cls, active, f_bar, left, right, retained):
    """Pull back <left, dD_0 right> without building D_0."""
    dims = tuple(ref.p if h else ref.n - ref.o for h in retained)
    start = 0
    for src in cls.blocks:
        end = start + len(cls.ret) * len(src.d)
        l, r = (x[start:end].reshape(len(cls.ret), len(src.d), -1) for x in (left, right))
        active[src.target] += _outer(l, r, 1)
        if retained:
            _slots(ref, f_bar, retained, l.reshape(*dims, -1), r.reshape(*dims, -1))
        start = end


def _copies(x, m):
    return np.einsum('aiaj->ij', x.reshape(len(x) // m, m, len(x) // m, m))


def reverse_class(ref, cls, weight, t_bar, active, f_bar):
    """Reverse physical amplitudes, the projected spectral function and augmented QR.

    Return one source cotangent per ordered spin word plus the model cotangent.
    Contributions to active Hamiltonians and external Fock blocks are accumulated.
    """
    holes = (True,) * cls.nh + (False,) * cls.nv
    if not ref.order:
        sources, a_bar = [], np.zeros_like(weight)
        for src, t in zip(cls.blocks, t_bar):
            b, d, a = _spectrum(ref, src.spec, holes, weight, t, f_bar)
            active[src.target] += d
            sources.append(b)
            a_bar += a
        return sources, a_bar

    # Return through the physical rows of Q and the bilinear projected source.
    y = cls.y
    tx = cls.stack(t_bar)
    t_proj = cls.free_view(y.T @ tx)
    b, d, a_bar = _spectrum(ref, cls.spec, holes[:1], weight, t_proj, f_bar)
    b = cls.matrix(b)
    b_bar = y @ b
    y_bar = tx @ cls.matrix(cls.spec.t).T + cls.b @ b.T + 2 * cls.hy @ d
    tail_bar = 2 * cls.hf @ d
    _action(ref, cls, active, f_bar, y @ d, y, holes[1:])
    a_bar += _copies(cls.tail @ d @ cls.tail.T, ref.m)

    # Horizontal QR differential transposed. Only physical rows of d[Z;eta I] vary.
    q_bar = np.vstack((y_bar, tail_bar))
    rhs = y_bar - y @ (cls.q.T @ q_bar)
    z_bar = solve_triangular(cls.r, rhs.T).T
    panels = np.hsplit(z_bar, cls.order)
    for i in range(cls.order - 1, 0, -1):
        l, r = panels[i], cls.z[i - 1]
        _action(ref, cls, active, f_bar, l, r, holes[1:])
        a_bar -= _copies(r.T @ l, ref.m)
        panels[i - 1][:] += cls.action(l) - l * cls.av
    return cls.unstack(b_bar + panels[0]), herm(a_bar)


def reverse_pair(ref, pair, trace, x_bar, g_bar, f_bar):
    """2h2p wedge pair. Expand only spatial labels, never a molecular FCI tensor."""
    w = -(x_bar + trace * pair.v)
    v_bar = trace * pair.x + pair.f * w
    i, j = pair.ih.T
    a, b = pair.iv.T
    np.add.at(g_bar, (a, i, b, j), v_bar)
    equal = pair.spin[0] == pair.spin[1]
    if equal:
        np.add.at(g_bar, (a, j, b, i), -v_bar)

    dims = (ref.p,) * 2 + (ref.n - ref.o,) * 2

    def expanded(x):
        if not equal:
            return x.reshape(dims)
        # Isometric embedding, 1/sqrt(2) per equal-spin wedge.
        result = np.zeros(dims)
        result[i, j, a - ref.o, b - ref.o] = 0.5 * x
        result -= result.swapaxes(0, 1)
        result -= result.swapaxes(2, 3)
        return result

    if np.min(ref.s * pair.off**2) >= 52.0:
        left, right, nodes = expanded(pair.f * w), expanded(pair.x), None
    else:
        left, right = expanded(w), expanded(pair.v)
        h, v = -ref.eps[: ref.p], ref.eps[ref.o :]
        nodes = (h[:, None] + h)[..., None, None] + (v[:, None] + v)
    _slots(ref, f_bar, (True, True, False, False), left, right, nodes)
