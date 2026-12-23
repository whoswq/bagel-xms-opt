"""Real spin-scalar Dyall PT2 in a CSF row basis, using NumPy or CuPy.

Each column is indexed by (free spatial orbital, model root). A retained
orbital offset is part of the row Hamiltonian D0. Only the free orbital's
offset enters the final spectral function. All dense algebra uses FP64.
"""
from contextlib import nullcontext
from math import isfinite
import warnings

import numpy as np
from scipy.linalg.lapack import get_lapack_funcs


def orders(order, nh, nv):
    """Use the same Krylov depths as scalar.krylov for each external class."""
    if nh not in range(3) or nv not in range(3) or not nh + nv:
        raise ValueError("invalid excitation class")
    if nh == nv == 2:
        return 0
    if order in ("balanced", "extended"):
        if nh + nv == 3 or (order == "extended" and (nh, nv) == (1, 0)):
            return 6
        if nh == nv == 1:
            return 5
        return 4 if nh == 2 else 3
    return _depth(order)


def _depth(order):
    if not isinstance(order, (int, np.integer)) or order <= 0:
        raise ValueError("expected a positive Krylov depth")
    return int(order)


def _budget(max_mib, elements, s, eta=1.0):
    if not all(isfinite(x) and x > 0 for x in (max_mib, s, eta)):
        raise ValueError("expected positive finite workspace, damping and augmentation")
    if elements * 8 > max_mib * 2**20:
        raise MemoryError(f"CSF projection needs approximately {elements * 8 / 2**20:.1f} MiB")


def _real(x, xp):
    x = xp.asarray(x)
    if x.dtype.kind not in "fiu":
        raise ValueError("expected real CSF arrays")
    return x.astype(xp.float64, copy=False)


def _sym(x):
    return (x + x.T) * 0.5


def _triangular(matrix, rhs, xp, lower=True):
    if xp is np:
        from scipy.linalg import solve_triangular

        return solve_triangular(matrix, rhs, lower=lower, check_finite=False)
    from cupyx.scipy.linalg import solve_triangular

    return solve_triangular(matrix, rhs, lower=lower)


def _errors(xp):
    if xp is np:
        return nullcontext()
    import cupyx

    return cupyx.errstate(linalg="raise")


def _spectrum(h, drive, e, offset, s, xp):
    """Apply -f_s(D + offset - A) in a separable eigenbasis."""
    w, u = xp.linalg.eigh(_sym(h))
    nodes = w[:, None, None] + offset[None, :, None] - e[None, None, :]
    v = (u.T @ drive).reshape(nodes.shape)
    exponent = -s * nodes**2
    f = -xp.expm1(exponent) / xp.where(nodes == 0.0, 1.0, nodes)
    t = -f * v
    corr = _sym(v.reshape(-1, len(e)).T @ t.reshape(-1, len(e)))
    stats = xp.stack((xp.sum(v * v), xp.sum(v * v * xp.exp(exponent)), xp.sum(t * t)))
    if not bool(xp.isfinite(stats).all() & xp.isfinite(corr).all()):
        raise np.linalg.LinAlgError("nonfinite CSF spectral projection")
    return corr, stats, u, nodes, f, v, t


def finish(h, drive, e, offset, s, *, xp=np, max_mib=2048.0):
    """Return the symmetric correction and three squared norms of a projected block.

    The diagnostics measure the projected source, damped weight, and projected
    amplitudes in that order. The model and free-orbital frames are diagonal.
    """
    h, drive, e, offset = (_real(x, xp) for x in (h, drive, e, offset))
    k = len(h)
    width = len(e) * len(offset)
    if (
        not k
        or not width
        or h.shape != (k, k)
        or drive.shape != (k, width)
        or e.ndim != 1
        or offset.ndim != 1
    ):
        raise ValueError("incompatible CSF spectral dimensions")
    _budget(max_mib, 5 * k * k + 9 * k * width, s)
    with _errors(xp):
        return _spectrum(h, drive, e, offset, s, xp)[:2]


def _pencil(moments, e, offset, order, eta, s, xp, max_mib, tangent=None, *, amplitudes=False):
    moments, e, offset = (_real(x, xp) for x in (moments, e, offset))
    width = len(e) * len(offset)
    if not width or e.ndim != 1 or offset.ndim != 1 or moments.shape != (2 * order, width, width):
        raise ValueError("invalid CSF moment dimensions")
    k = order * width
    moving = tangent is not None
    _budget(max_mib, (18 * k * k + 24 * k * width) if moving else (12 * k * k + 10 * k * width), s, eta)
    if not bool(xp.isfinite(e).all() & xp.isfinite(offset).all() & xp.isfinite(moments).all()):
        raise ValueError("nonfinite CSF moment inputs")
    roots = xp.tile(e, len(offset))
    diff = roots[None, :] - roots[:, None]
    gram = xp.empty((k, k), dtype=xp.float64)
    h = xp.empty_like(gram)
    if moving:
        dm, da, doffset = tangent
        drow = _real(dm, xp)
        if drow.shape != moments.shape or not bool(xp.isfinite(drow).all()):
            raise ValueError("invalid CSF moment derivative")
        da = _matrix(da, len(e), xp)
        doffset = _matrix(doffset, len(offset), xp)
        dg, dh = xp.empty_like(gram), xp.empty_like(h)
    row = moments
    for i in range(order):
        part = slice(i * width, (i + 1) * width)
        gram[part] = row[:order].transpose(1, 0, 2).reshape(width, k)
        h[part] = row[1 : order + 1].transpose(1, 0, 2).reshape(width, k)
        if moving:
            dg[part] = drow[:order].transpose(1, 0, 2).reshape(width, k)
            dh[part] = drow[1 : order + 1].transpose(1, 0, 2).reshape(width, k)
            if i + 1 < order:
                # Differentiate G_{i+1,j}=G_{i,j+1}+G_{i,j} Abar-Abar G_{i,j}.
                left = _right(row[:-1].swapaxes(1, 2), da).swapaxes(1, 2)
                drow = drow[1:] + drow[:-1] * diff + _right(row[:-1], da) - left
                del left
        if i + 1 < order:
            row = row[1:] + row[:-1] * diff
    del row, diff
    drive = gram[:, :width].copy()
    idx = xp.arange(k)
    gram[idx, idx] += eta**2
    origin = e[0]
    h += gram * (xp.tile(roots, order) - origin)
    if moving:
        dh += dg * (xp.tile(roots, order) - origin) + _right(gram, da)
        ddrive = dg[:, :width].copy()
        del drow
    gram = _sym(gram)
    inv = 1.0 / xp.sqrt(xp.maximum(gram.diagonal(), eta**2))
    scaled = (gram * inv) * inv[:, None]
    del gram
    chol = xp.linalg.cholesky(scaled)
    # Preserve the reference LAPACK 1-norm condition test. Transfer one
    # triangular factor and one scalar, never the CSF source or Krylov basis.
    factor = chol if xp is np else xp.asnumpy(chol)
    norm = float(xp.linalg.norm(scaled, 1))
    rcond, info = get_lapack_funcs("pocon", (factor,))(factor, norm, uplo="L")
    if info or not isfinite(rcond) or rcond < 1.0e-13:
        raise np.linalg.LinAlgError("ill-conditioned moment projection")
    del factor, scaled

    def whiten(x):
        t = _triangular(chol, inv[:, None] * x, xp)
        return _triangular(chol, inv[:, None] * t.T, xp).T

    d = whiten(h)
    drive = _triangular(chol, inv[:, None] * drive, xp)
    del h
    if moving or amplitudes:
        spectrum = _spectrum(d, drive, e - origin, offset, s, xp)
        correction, diagnostics, u, _, _, _, t = spectrum
        tc = u @ t.reshape(drive.shape)
        # W^T maps coefficients back to the original unwhitened columns.
        c = inv[:, None] * _triangular(chol.T, tc, xp, lower=False)
        if not bool(xp.isfinite(c).all()):
            raise np.linalg.LinAlgError("nonfinite CSF moment coefficients")
        if not moving:
            return dict(correction=correction, coefficients=c)
    if moving:
        # W G W^T = I. Take the horizontal derivative dW = P W with
        # P = -W dG W^T / 2. Column rotations then cancel from Z W^T T.
        p = -0.5 * _sym(whiten(dg))
        dd = _sym(whiten(dh)) + 2 * _sym(p @ _sym(d))
        db = _triangular(chol, inv[:, None] * ddrive, xp) + p @ drive
        dk, dt = _direction(spectrum, db, dd, da, doffset, s, xp, max_mib)
        dc = inv[:, None] * _triangular(chol.T, dt + p @ tc, xp, lower=False)
        if not all(bool(xp.isfinite(x).all()) for x in (dk, dc)):
            raise np.linalg.LinAlgError("nonfinite CSF moment response")
        return dict(
            correction=correction,
            diagnostics=diagnostics,
            rcond=float(rcond),
            dcorrection=dk,
            coefficients=c,
            dcoefficients=dc,
        )
    del chol
    correction, diagnostics = finish(d, drive, e - origin, offset, s, xp=xp, max_mib=max_mib)
    return correction, diagnostics, float(rcond)


def _solve_pencil(moments, e, offset, order, eta, s, xp, max_mib, amplitudes):
    order = _depth(order)
    try:
        with _errors(xp):
            return _pencil(moments, e, offset, order, eta, s, xp, max_mib, amplitudes=amplitudes)
    except Exception as exc:
        if xp is np or not (
            isinstance(exc, (MemoryError, np.linalg.LinAlgError))
            or type(exc).__module__.startswith(("cupy", "cuda"))
        ):
            raise
        warnings.warn(f"CSF moment pencil retry on CPU: {exc}", RuntimeWarning, stacklevel=2)
    arrays = (xp.asnumpy(x) for x in (moments, e, offset))
    result = _pencil(*arrays, order, eta, s, np, max_mib, amplitudes=amplitudes)
    if amplitudes:
        return {key: xp.asarray(x) for key, x in result.items()}
    c, d, r = result
    return xp.asarray(c), xp.asarray(d), r


def pencil(moments, e, offset, order, eta, s, *, xp=np, max_mib=2048.0):
    """Solve an augmented moment pencil, preserving the full CSF subspace.

    A device failure retries the same reduced problem on the host. A singular
    host pencil raises LinAlgError so the caller can rebuild by augmented QR.
    """
    return _solve_pencil(moments, e, offset, order, eta, s, xp, max_mib, False)


def pencil_amplitudes(moments, e, offset, order, eta, s, *, xp=np, max_mib=2048.0):
    """Return the correction and ordered amplitude coefficients in the raw Krylov basis.

    For width = nfree * nroots, coefficients has shape (order * width, width).
    Each row tile of [B, Lambda(B), ...] @ coefficients is independent.
    """
    return _solve_pencil(moments, e, offset, order, eta, s, xp, max_mib, True)


def pencil_direction(moments, e, offset, order, eta, s, dmoments, da, doffset, *, xp=np, max_mib=2048.0):
    """Differentiate a reduced moment pencil without forming the full CSF basis.

    Moments M_j=B.T @ Lambda^j(B) and their derivatives must use fixed
    frames. The unperturbed e and offset are diagonal. da and doffset can
    include all off-diagonal variations. For each physical row tile Z of
    the raw Krylov columns the ordered amplitude is Z @ coefficients and
    its tangent is dZ @ coefficients + Z @ dcoefficients.
    """
    with _errors(xp):
        return _pencil(moments, e, offset, _depth(order), eta, s, xp, max_mib, (dmoments, da, doffset))


def _divided(x, y, s, xp):
    """Stable f_s[x,y] for coincident, resonant and widely separated nodes."""
    swap = xp.abs(x) < xp.abs(y)
    u = xp.where(swap, y, x)
    v = xp.where(swap, x, y)

    def exprel(a):
        return xp.where(a == 0.0, 1.0, xp.expm1(a) / xp.where(a == 0.0, 1.0, a))

    num = (u + v) * xp.exp(-s * v * v) * exprel(-s * (u + v) * (u - v)) - v * exprel(-s * v * v)
    return xp.where(u == 0.0, s, s * num / xp.where(u == 0.0, 1.0, u))


def _frechet(nodes, v, direction, axis, s, xp, limit):
    """Vary one term of the Kronecker sum, tiling both rows and spectators."""
    shape = xp.moveaxis(nodes, axis, 0).shape
    n = shape[0]
    x, b = (xp.moveaxis(a, axis, 0).reshape(n, -1) for a in (nodes, v))
    out = xp.zeros_like(b)
    row = min(n, 32, max(1, limit // n))
    chunk = max(1, limit // (n * row))
    for i in range(0, n, row):
        rows = slice(i, i + row)
        for j in range(0, x.shape[1], chunk):
            cols = slice(j, j + chunk)
            diff = _divided(x[rows, None, cols], x[None, :, cols], s, xp)
            out[rows, cols] = xp.sum(diff * direction[rows, :, None] * b[None, :, cols], axis=1)
    return xp.moveaxis(out.reshape(shape), 0, axis)


def _amplitude_tangent(nodes, f, v, t, db, directions, s, xp, max_mib):
    dt = -f * db
    if bool(xp.min(s * nodes**2) >= 52.0):
        # In this range the exponential tail is below FP64 roundoff and
        # the divided differences factor as -f(x)f(y).
        for axis, op in enumerate(directions):
            x = xp.moveaxis(t, axis, 0)
            y = (op @ x.reshape(len(op), -1)).reshape(x.shape)
            dt -= f * xp.moveaxis(y, 0, axis)
    else:
        limit = min(500000, int(max_mib * 2**20 // (8 * 32)))
        if limit < max(v.shape):
            raise MemoryError("insufficient workspace for one divided-difference fibre")
        for axis, op in enumerate(directions):
            dt -= _frechet(nodes, v, op, axis, s, xp, limit)
    return dt


def _direction(spectrum, ddrive, dh, da, doffset, s, xp, max_mib):
    _, _, u, nodes, f, v, t = spectrum
    db = (u.T @ ddrive).reshape(v.shape)
    directions = (_sym(u.T @ dh @ u), doffset, -da)
    dt = _amplitude_tangent(nodes, f, v, t, db, directions, s, xp, max_mib)
    left, right, dl, dr = (x.reshape(-1, len(da)) for x in (v, t, db, dt))
    return _sym(dl.T @ right + left.T @ dr), u @ dt.reshape(ddrive.shape)


def _matrix(x, n, xp):
    x = _real(x, xp)
    if x.shape == (n,):
        return xp.diag(x)
    if x.shape != (n, n) or not bool(xp.allclose(x, x.T, rtol=0.0, atol=1.0e-10)):
        raise ValueError("expected a symmetric operator in the input frame")
    return _sym(x)


def pair_direction(g, closed, virtual, dg, dclosed, dvirtual, s=100.0, *, xp=np, max_mib=2048.0):
    """2h2p scalar and amplitude response with the active CSF as spectator.

    g and dg have axes (virtual, closed, virtual, closed). The unperturbed
    orbital energies are diagonal. dclosed and dvirtual can have nonzero
    off-diagonal entries. The scalar correction multiplies the model identity.
    The spatial amplitudes have metric 2I-P, where P exchanges the two
    virtual labels. This dense check requires one complete external block.
    """
    g, closed, virtual, dg = (_real(x, xp) for x in (g, closed, virtual, dg))
    p, v = len(closed), len(virtual)
    if (
        not p
        or not v
        or closed.ndim != 1
        or virtual.ndim != 1
        or g.shape != (v, p, v, p)
        or dg.shape != g.shape
    ):
        raise ValueError("invalid 2h2p source or energies")
    _budget(max_mib, 16 * g.size + 2 * (p * p + v * v), s)
    hole, particle = -_matrix(dclosed, p, xp), _matrix(dvirtual, v, xp)
    single = virtual[:, None] - closed[None, :]
    nodes = single[:, :, None, None] + single[None, None, :, :]
    f = -xp.expm1(-s * nodes**2) / xp.where(nodes == 0.0, 1.0, nodes)
    t = -f * g
    dt = _amplitude_tangent(nodes, f, g, t, dg, (particle, hole, particle, hole), s, xp, max_mib)
    weighted = 2.0 * t - t.swapaxes(0, 2)
    result = dict(
        correction=xp.sum(g * weighted),
        dcorrection=xp.sum(dg * weighted) + xp.sum((2.0 * g - g.swapaxes(0, 2)) * dt),
        amplitudes=t,
        damplitudes=dt,
        norm2=xp.sum(t * weighted),
        cross=xp.sum(dt * weighted),
    )
    if not all(bool(xp.isfinite(x).all()) for x in result.values()):
        raise np.linalg.LinAlgError("nonfinite 2h2p direction")
    return result


def _frame(x, xp):
    x = _real(x, xp)
    if x.ndim == 1:
        return x, None
    return xp.linalg.eigh(_matrix(x, len(x), xp))


def _basis(x, root, free, m, inverse=False):
    """Change the two column frames without constructing a Kronecker matrix."""
    shape = x.shape
    x = x.reshape(len(x), -1, m)
    if root is not None:
        x = x @ (root.T if inverse else root)
    if free is not None:
        x = (free if inverse else free.T) @ x
    return x.reshape(shape)


def _apply(op, x, xp):
    y = op(x) if callable(op) else op @ x
    if y.shape != x.shape or y.dtype != xp.float64:
        raise ValueError("CSF operator must preserve the shape and FP64 type of its RHS")
    return y


def _right(x, a):
    return (x.reshape(-1, len(a)) @ a).reshape(x.shape)


def project(b, action, e, offset, order, eta=1.0e-6, s=100.0, *, xp=np, max_mib=2048.0, tangent=None):
    """Augmented QR and an optional directional derivative in fixed CSF frames.

    b has shape (rows, free * roots). action is a symmetric D0 matrix or a
    callable applying it to a panel. e and offset are symmetric matrices or
    diagonals. tangent=(db, daction, da, doffset) uses the same input frames.
    The returned amplitudes are the ordered lifted coefficients Y @ T_c.
    A physical molecular NAC additionally requires the external permutation
    map, graph normalization, orbital connection and relaxed SA response.
    """
    order = _depth(order)
    b = _real(b, xp)
    m, nf = len(e), len(offset)
    width = nf * m
    if not width or b.ndim != 2 or not len(b) or b.shape[1] != width:
        raise ValueError("incompatible CSF source and model dimensions")
    k = width * order
    rows = len(b)
    moving = tangent is not None
    elements = (12 if moving else 6) * (rows + k) * k + 10 * k * k + (24 if moving else 10) * k * width
    _budget(max_mib, elements, s, eta)
    with _errors(xp):
        e, root = _frame(e, xp)
        offset, free = _frame(offset, xp)
        b = _basis(b, root, free, m)
        if moving:
            db, daction, da, doffset = tangent
            db = _real(db, xp)
            if db.shape != b.shape:
                raise ValueError("CSF source tangent has the wrong shape")
            db = _basis(db, root, free, m)
            da = _matrix(da, m, xp)
            doffset = _matrix(doffset, nf, xp)
            if root is not None:
                da = root.T @ da @ root
            if free is not None:
                doffset = free.T @ doffset @ free

        # Build [Z; eta I] directly. The augmented rows make QR well defined
        # even for a rank-deficient or identically zero physical source.
        pad = xp.zeros((rows + k, k), dtype=xp.float64)
        idx = xp.arange(k)
        pad[rows + idx, idx] = eta
        pad[:rows, :width] = b
        if moving:
            dz = xp.zeros_like(pad)
            dz[:rows, :width] = db
        a = xp.tile(e, nf)
        for j in range(width, k, width):
            prev = pad[:rows, j - width : j]
            pad[:rows, j : j + width] = _apply(action, prev, xp) - prev * a
            if moving:
                x = dz[:rows, j - width : j]
                dz[:rows, j : j + width] = (
                    _apply(action, x, xp) + _apply(daction, prev, xp) - x * a - _right(prev, da)
                )
                del x
            del prev
        q, r = xp.linalg.qr(pad, mode="reduced")
        del pad
        y, tail = q[:rows], q[rows:]
        drive = y.T @ b
        aux = xp.tile(a, order)
        h = tail.T @ (aux[:, None] * tail)
        if moving:
            # The horizontal lift is sufficient since the physical amplitudes
            # and the model correction are invariant to QR column rotations.
            dz -= q @ (y.T @ dz[:rows])
            dq = _triangular(r.T, dz.T, xp).T
            dy, dtail = dq[:rows], dq[rows:]
            del dz
            ddrive = dy.T @ b + y.T @ db
            dh = tail.T @ _right(tail.T, da).T
            dh += 2 * _sym(dtail.T @ (aux[:, None] * tail))
        for j in range(0, k, width):
            part = slice(j, j + width)
            hy = _apply(action, y[:, part], xp)
            h[:, part] += y.T @ hy
            if moving:
                cross = dy.T @ hy
                dh[:, part] += y.T @ _apply(daction, y[:, part], xp) + cross
                dh[part] += cross.T
        spectrum = _spectrum(h, drive, e, offset, s, xp)
        correction, diagnostics, u, _, _, _, t = spectrum
        tc = u @ t.reshape(drive.shape)
        result = dict(
            correction=correction,
            diagnostics=diagnostics,
            amplitudes=_basis(y @ tc, root, free, m, inverse=True),
        )
        if moving:
            dk, dtc = _direction(spectrum, ddrive, dh, da, doffset, s, xp, max_mib)
            result.update(dcorrection=dk, damplitudes=_basis(dy @ tc + y @ dtc, root, free, m, inverse=True))
        if root is not None:
            result["correction"] = root @ correction @ root.T
            if moving:
                result["dcorrection"] = root @ dk @ root.T
        if not all(bool(xp.isfinite(x).all()) for x in result.values()):
            raise np.linalg.LinAlgError("nonfinite CSF projection or tangent")
        return result


def physical_pair(amplitudes, space, *, xp=np, max_mib=2048.0):
    """Project 0h2p or 2h0p ordered coefficients onto the physical subspace.

    The input panel is (retained * CSFs, free * roots), with identical
    spatial extents for the two slots. The result keeps both orientations
    and their original normalization. Apply the same map to a tangent or
    an adjoint. It is an orthogonal projector in this representation.
    """
    from .graph import Space, generator

    if space.tail != (1, 1):
        raise ValueError("two singly occupied external slots required")
    amp = _real(amplitudes, xp)
    d = len(space)
    if amp.ndim != 2 or not d or not len(amp) or len(amp) % d:
        raise ValueError("invalid external CSF pair panel")
    n = len(amp) // d
    if not amp.shape[1] or amp.shape[1] % n:
        raise ValueError("incompatible ordered orbital dimensions")
    _budget(max_mib, amp.size + 8 * d, 1.0)

    # E_ij† E_ij = I - P_spin in the singly occupied pair. The final
    # two spin couplings in a total singlet have definite exchange parity.
    # Thus singlet rows need a symmetric spatial amplitude, triplets the
    # antisymmetric one, including exact zeros for equal spatial labels.
    a = space.a
    target = Space(a, space.ne, (2, 0))
    jump = generator(target, space, a, a + 1)
    if not (np.all(np.diff(jump.indptr) == 1) and np.allclose(jump.data**2, 2.0, rtol=0.0, atol=1.0e-12)):
        raise ValueError("unexpected pair coupling basis")
    sign = np.full(d, -1.0)
    sign[jump.indices] = 1.0
    x = amp.reshape(n, d, n, -1)
    out = xp.empty(x.shape, dtype=xp.float64)
    xp.multiply(x.swapaxes(0, 2), xp.asarray(sign)[None, :, None, None], out=out)
    out += x
    out *= 0.5
    return out.reshape(amp.shape)


def physical_triple(amplitudes, nh, nv, *, xp=np, max_mib=2048.0):
    """Project the two recoupled channels used by Problem._tiles for triples.

    Axes are (channel, retained1, retained2, CSF, free, root), holes first
    in the spatial ordering. Channels correspond to (D+E)/2 and sqrt(3)
    times (D-E)/2 respectively. Their spatial exchange parities are +1 and
    -1. The two particle slots in 1h2p are both retained. The 2h1p hole
    slots straddle the column and row axes and must be projected together.
    """
    if (nh, nv) not in ((1, 2), (2, 1)):
        raise ValueError("expected 1h2p or 2h1p")
    x = _real(amplitudes, xp)
    other = 2 if nv == 2 else 4
    if x.ndim != 6 or x.shape[0] != 2 or not x.size or x.shape[1] != x.shape[other]:
        raise ValueError("incompatible triple channels or retained and free axes")
    _budget(max_mib, x.size, 1.0)
    out = xp.empty_like(x)
    swap = x.swapaxes(1, other)
    xp.add(x[0], swap[0], out=out[0])
    xp.subtract(x[1], swap[1], out=out[1])
    out *= 0.5
    return out


def observables(heff, dheff, gram, cross, *, xp=np, min_gap=1.0e-7):
    """Normalize a physical CSF graph and form adiabatic directional observables.

    For unnormalized physical columns X, gram = X.T @ X. The caller must
    supply cross = X.T @ dX including the moving orbital basis connection.
    All four arguments use the same fixed model frame. Unresolved individual
    slopes and couplings are NaN inside a degenerate cluster. The numerator
    remains available for a subsequent degenerate-subspace analysis.
    """
    n = len(heff)
    if not n or not isfinite(min_gap) or min_gap < 0.0:
        raise ValueError("invalid model size or gap threshold")
    h, dh, g = (_matrix(x, n, xp) for x in (heff, dheff, gram))
    cross = _real(cross, xp)
    if cross.shape != (n, n) or not bool(xp.isfinite(cross).all()):
        raise ValueError("invalid derivative overlap")
    with _errors(xp):
        eig, w = xp.linalg.eigh(g)
        if not bool(eig.min() > 0.9999999):
            raise np.linalg.LinAlgError("lost reference columns in physical graph")
        z = xp.sqrt(eig)
        r = (w / z) @ w.T
        den = z[:, None] * z[None, :] * (z[:, None] + z[None, :])
        dr = -w @ ((w.T @ (cross + cross.T) @ w) / den) @ w.T
        connection = r @ (cross @ r + g @ dr)
        if not bool(xp.linalg.norm(connection + connection.T) < 1.0e-8):
            raise np.linalg.LinAlgError("non-orthogonal normalized CSF graph tangent")
        energies, u = xp.linalg.eigh(h)
        gap = energies[None, :] - energies[:, None]
        connection = u.T @ connection @ u
        numerator = _sym(u.T @ dh @ u + gap * connection)
        if not bool(xp.isfinite(numerator).all()):
            raise np.linalg.LinAlgError("nonfinite adiabatic derivative")
        regular = xp.abs(gap) > min_gap
        diagonal = xp.eye(n, dtype=bool)
        nac = xp.where(regular, numerator / xp.where(regular, gap, 1.0), xp.nan)
        grad = xp.where(xp.all(regular | diagonal, axis=1), numerator.diagonal(), xp.nan)
        return dict(
            energies=energies,
            gradients=grad,
            nac=xp.where(diagonal, 0.0, nac),
            numerator=numerator,
            connection=connection,
        )
