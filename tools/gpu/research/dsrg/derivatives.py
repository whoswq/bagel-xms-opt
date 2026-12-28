# SPDX-License-Identifier: GPL-3.0-or-later
"""Analytic nuclear derivatives of the contracted spin-free effective Hamiltonian.

The Cartesian entry point uses batched adjoints on the response device.
The independent forward reference takes a complete tangent including the
SA-CASSCF response and derivatives of the orthonormal DF factors.
"""
from math import prod

import numpy as np

from .ao import AOFactors
from .codegen import program
from .density import Project, average, densities, fold, rotate
from .solver import _contract, _semicanonical, _validate, solve
from ..common.df import workspace_bytes


def _sym(x):
    return (x + x.T) * .5


def _skew(x):
    return (x - x.T) * .5


def _expect(w, dm):
    """Matrix of a raw operator. Keep both orders of the transition."""
    m = dm.shape[-1]
    return (w.reshape(-1) @ dm.reshape(-1, m*m)).reshape(m, m)


def _project_dot(P, d, w):
    """Derivative at fixed W, including all SA contractions of its rank-3 term."""
    one, two, three = d
    out = np.zeros_like(P.eye)
    for i, dm in enumerate(d, 1):
        if i in w and (i != 3 or dm.ndim == 8):
            out += _expect(w[i], dm)
    if 3 in w and three.ndim == 6:
        out += P.eye * (w[3].ravel() @ three.ravel())
        g, G = average(np, one), average(np, two)
        d1 = one - g[..., None, None]*P.eye
        x = np.einsum("pq,rsij->pqrsij", g, P.d1)
        x += np.einsum("pq,rsij->pqrsij", P.g, d1)
        both = x + x.transpose(2, 3, 0, 1, 4, 5)
        d2 = two - G[..., None, None]*P.eye - both + .5*both.swapaxes(1, 3)
        k = fold(np, w[3]).reshape(g.size, G.size)
        out += _expect(g.ravel() @ k, P.d2) + _expect(P.g.ravel() @ k, d2)
        out += _expect(k @ G.ravel(), P.d1) + _expect(k @ P.G.ravel(), d1)
    return _sym(out)


def _densities(a, ne, ci, dc, cap, full):
    # Bilinearity gives the exact derivative from the two off-diagonal blocks.
    m = ci.shape[1]
    dms = densities(np, a, ne, np.column_stack((ci, dc)), cap, True)[:3]
    base, tangent = [], []
    for i, dm in enumerate(dms, 1):
        b = dm[..., :m, :m]
        t = dm[..., m:, :m] + dm[..., :m, m:]
        if i == 3 and not full:
            b, t = average(np, b), average(np, t)
        base.append(b.copy())
        tangent.append(t)
    return base, tangent


def _jk(b, db, sl, d, dd):
    """Closed or active J - K/2, with both DF legs differentiated."""
    x, dx = b[:, :, sl], db[:, :, sl]
    w = np.einsum("Qij,ij->Q", x[:, sl], d)
    dw = np.einsum("Qij,ij->Q", dx[:, sl], d) + np.einsum("Qij,ij->Q", x[:, sl], dd)
    j = np.einsum("Q,Qij->ij", w, b)
    dj = np.einsum("Q,Qij->ij", w, db) + np.einsum("Q,Qij->ij", dw, b)
    def exchange(l, r):
        return np.einsum("Qpi,Qqi->pq", l, r, optimize=True)
    y = x @ d
    k = exchange(y, x)
    dk = exchange(dx @ d + x @ dd, x) + exchange(y, dx)
    return j-.5*k, dj-.5*dk


def _external_rotation(terms, t, omega, p, a, P):
    """P S Q T P before antisymmetrization, S is the MO connection."""
    singles = [term for term in terms if len(term.left) == 2]
    out = np.zeros_like(P.eye)
    if singles:
        sl = dict(c=slice(p), u=slice(p, p+a), v=slice(p+a, None))
        left = {key: omega[sl[key[0]], sl[key[1]]] for key in {x.left for x in singles}}
        for r, w in _contract(np, left, t, singles, True).items():
            if r == 0:
                out += w*P.eye
            elif r in (1, 2):
                out += _expect(w, (P.one, P.two)[r-1])
            else:
                raise AssertionError("unexpected external rotation rank")
    return out


def _arrays(data, tangent, cap):
    c, a, ne, k, h, b, ci = _validate(data)
    n = len(h)
    if isinstance(b, AOFactors):
        raise ValueError("response requires explicit MO DF factors and their derivatives")
    # Dense reference branch. Include Fréchet temporaries for one sector.
    sizes = dict(c=c-k, u=a, v=n-c-a)
    largest = max(sum(prod(sizes[i] for i in key)
                      for key in {x.left for x in terms} | {x.right for x in terms})
                  for terms in program().values())
    if cap < 8*(24*largest + 10*n*(c+a)*len(b)):
        raise MemoryError("insufficient workspace for dense response amplitudes and DF legs")
    def get(name, shape):
        z = np.asarray(tangent[name])
        if z.shape != shape or z.dtype.kind not in "fiu" or not np.isfinite(z).all():
            raise ValueError("invalid real tangent "+name)
        return z.astype(np.float64, copy=False)
    dh, db, dc = (get(key, x.shape) for key, x in zip(("h1", "df", "ci"), (h, b, ci)))
    dn = float(get("enuc", ()))
    omega = get("connection", h.shape)
    for name, z, sign in (("dh", dh, 1), ("dB", db, 1), ("orbital connection", omega, -1),
                          ("model connection", ci.T @ dc, -1)):
        if not np.allclose(z, sign*z.swapaxes(-1, -2), rtol=0., atol=2.e-8):
            raise ValueError("inconsistent symmetry of "+name)
    return c, a, ne, k, h, np.asarray(b, dtype=np.float64), ci, dh, db, dc, dn, _skew(omega)


def _pair_adjoint(l, eps, p, o, s):
    """Pull back the scalar 2h2p correction once for all nuclear directions.

    E = <2V - V_exchange, r_{2s}(L) V>. Exchange commutes with L. The
    equal contributions from both holes and both particles are combined.
    """
    from .solver import _flow
    from .tangent_blocks import _divided
    b = l[o:, :p].swapaxes(0, 1)
    nv = len(b[0])
    x = b.reshape(p*nv, -1)
    v = (x @ x.T).reshape(p, nv, p, nv)
    gap = eps[:p, None] - eps[o:]
    delta = gap[:, :, None, None] + gap
    u = 2*v - v.swapaxes(1, 3)
    r, _ = _flow(np, delta, 2*s)
    db = (4*(u*r).reshape(p*nv, -1) @ x).reshape(b.shape).swapaxes(0, 1)

    def pull(axis, n):
        a, y, d = [np.moveaxis(z, axis, -1).reshape(-1, n) for z in (u, v, delta)]
        out = np.zeros((n, n))
        step = max(1, (1 << 17)//(n*n))
        for start in range(0, len(d), step):
            sl = slice(start, start+step)
            dr, _ = _divided(d[sl, :, None], d[sl, None, :], 2*s)
            out += np.einsum("bi,bij,bj->ij", a[sl], dr, y[sl])
        return 2*_sym(out)

    return db, pull(0, p), -pull(1, nv)


def _jvp(data, tangent, s, full, cap, cache=None):
    from .tangent_blocks import amplitudes
    c, a, ne, k, h, b, ci, dh, db, dc, dn, omega = _arrays(data, tangent, cap)
    p, o, n = c-k, c-k+a, len(h)-k
    act = slice(c, c+a)
    base, dot = _densities(a, ne, ci, dc, cap, full)
    one, two = base[:2]
    g, dg = average(np, one), average(np, dot[0])
    jc, djc = _jk(b, db, slice(c), 2*np.eye(c), np.zeros((c, c)))
    fc, dfc = h+jc, dh+djc
    ja, dja = _jk(b, db, act, g, dg)
    f, df = (fc+ja)[k:, k:], (dfc+dja)[k:, k:]
    # CAS matrix in the original root basis, including frozen and nuclear terms.
    z = b[:, act, act].reshape(len(b), -1)
    dz = db[:, act, act].reshape(len(b), -1)
    dh0 = (dn + np.trace(dh[:c, :c] + dfc[:c, :c]))*np.eye(ci.shape[1])
    dh0 += _expect(dfc[act, act], one) + _expect(fc[act, act], dot[0])
    dh0 += _expect(_sym(dz.T @ z), two) + .5*_expect(z.T @ z, dot[1])
    conn = ci.T @ dc + _expect(omega[act, act], one)
    # Rotate at the central point only. Off-diagonal block derivatives of F
    # enter through the matrix-function derivative of each denominator.
    u, eps = _semicanonical(np, _sym(f), p, o)
    f, df, omega = (u.T @ x @ u for x in (f, df, omega[k:, k:]))
    def leg(x):
        return (u.T @ x[:, k:, k:c+a] @ u[:o, :o]).transpose(1, 2, 0).copy()
    l, dl = leg(b), leg(db)
    def rotated(dms):
        return [rotate(np, x, u[p:o, p:o], r) for r, x in enumerate(dms, 1)]
    P = Project(np, *rotated(base))
    dot = rotated(dot)
    dg = average(np, dot[0])
    changes = {}
    ext = np.zeros_like(conn)
    for name, terms in program().items():
        keys = sorted({x.left for x in terms} | {x.right for x in terms})
        if not s or (not p and "c" in keys[0]) or (n == o and "v" in keys[0]):
            changes[name] = np.zeros_like(dh0)
            continue
        if cache is not None and name == "2h2p":
            if name not in cache:
                cache[name] = _pair_adjoint(l, eps, p, o, s)
            gb, gc, gv = cache[name]
            changes[name] = P.eye*(np.vdot(gb, dl[o:, :p]) + np.vdot(gc, df[:p, :p])
                                   + np.vdot(gv, df[o:, o:]))
            continue
        m, t, dm, dt = amplitudes(l, dl, eps, f, df, P.g, dg, p, a, s, keys)
        w = _contract(np, m, t, terms, True)
        dw = _contract(np, dm, t, terms, True)
        for rank, x in _contract(np, m, dt, terms, True).items():
            dw[rank] += x
        changes[name] = P(dw) + _project_dot(P, dot, w)
        ext += _external_rotation(terms, t, omega, p, a, P)
        del m, t, dm, dt, w, dw
    return _sym(dh0), changes, _skew(conn), ext-ext.T


def _observables(ref, changes, gap_tol):
    dh0, sectors, conn, ext = changes
    R = ref["vectors"]
    dH = dh0 + sum(sectors.values())
    mixing = _sym(R.T @ dH @ R)
    connection = _skew(R.T @ conn @ R)
    correction = _skew(R.T @ ext @ R)
    return dict(_assemble(ref, mixing, connection, correction, gap_tol),
                dh0=dh0, sectors=sectors, dheff=dH)


def _assemble(ref, mixing, connection, correction, gap_tol):
    e = ref["energies"]
    delta = e[None, :] - e[:, None]
    gap = delta.reshape(delta.shape+(1,)*(mixing.ndim-2))
    # Covariant derivative in the moving orthonormal CAS model space.
    numerator = mixing + gap*connection
    masked = (np.abs(delta) <= gap_tol) & ~np.eye(len(e), dtype=bool)
    nac = np.full_like(mixing, np.nan)
    np.divide(numerator, gap, out=nac, where=np.abs(gap) > gap_tol)
    ii = np.diag_indices(len(e))
    nac[ii] = 0.
    return dict(energies=e, vectors=ref["vectors"], gradients=mixing[ii],
                mixing=mixing, connection=connection,
                numerator=numerator, nac=nac, external_correction=correction,
                nac_pt1=nac+correction, degenerate=masked)


def direction(data, tangent, *, s=.5, three_body="no2b", max_mib=2048, gap_tol=1.e-8):
    """Return a directional derivative and model NAC, bra i, ket j.

    tangent has keys h1, df, ci, enuc and connection=<MO|dMO>. The latter
    includes the moving AO basis. At degeneracy only the projected matrix
    has invariant meaning. No division is attempted for |gap| <= gap_tol.
    """
    if not 0 <= gap_tol < np.inf:
        raise ValueError("gap_tol must be finite and nonnegative")
    cap = workspace_bytes(np, max_mib)
    ref = solve(data, s=s, three_body=three_body, max_mib=max_mib)
    return _observables(ref, _jvp(data, tangent, s, three_body == "full", cap), gap_tol)


def _selection(m, roots, pairs):
    """Indices in energy order. Preserve the bra/ket order of requested pairs."""
    def checked(i):
        if (isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                or not 0 <= i < m):
            raise ValueError("invalid final-state index")
        return int(i)
    r = tuple(checked(i) for i in (() if roots is None else roots))
    p = tuple((checked(i), checked(j)) for i, j in (() if pairs is None else pairs))
    if not r and not p:
        raise ValueError("at least one gradient or state pair required")
    if len(set(r)) != len(r) or len(set(p)) != len(p) or any(i == j for i, j in p):
        raise ValueError("expected distinct gradients and off-diagonal pairs")
    return r, p


def _components(ref, fields, roots, pairs, full, external, s, gap_tol):
    gradients = fields[:len(roots)]
    terms = fields[len(roots):]
    stride = 2 if external and s else 1
    mixing = terms[::stride]
    ext = terms[1::2] if stride == 2 else np.zeros_like(mixing)
    i, j = np.asarray(pairs, dtype=int).reshape(-1, 2).T
    if full:
        m = len(roots)
        h = np.zeros((m, m)+fields.shape[1:])
        z = np.zeros_like(h)
        h[np.diag_indices(m)] = gradients
        h[i, j] = h[j, i] = mixing
        z[i, j], z[j, i] = ext, -ext
        out = _assemble(ref, h, np.zeros_like(h), z, gap_tol)
        if not external:
            del out["nac_pt1"], out["external_correction"]
        return out
    e = ref["energies"]
    gap = e[j]-e[i]
    masked = np.abs(gap) <= gap_tol
    nac = np.full_like(mixing, np.nan)
    np.divide(mixing, gap[:, None, None], out=nac, where=~masked[:, None, None])
    out = dict(energies=e, vectors=ref["vectors"], roots=roots, pairs=pairs,
               gradients=gradients, mixing=mixing, connection=np.zeros_like(mixing),
               numerator=mixing, nac=nac, degenerate=masked)
    if external:
        out.update(external_correction=ext, nac_pt1=nac+ext)
    return out


def cartesian(response, *, s=.5, max_mib=2048, gap_tol=1.e-8, method="auto",
              roots=None, pairs=None, external=True):
    """All Cartesian components in atomic units, final two axes (atom, xyz).

    Pass response.prepare(point). One SA reference and CP factorization are
    shared by all coordinates, roots and pairs. The reverse sweep uses the
    reference's device. The original CPU directional sweep remains available
    with method="forward" and for direction-only response implementations.

    By default return the full matrices. Supply roots or pairs for compact
    arrays in the requested order (zero-based, final energy eigenstates).
    Omitted lists are then empty. external=False omits the first-order
    external wavefunction correction and its CP right-hand sides.
    """
    if not 0 <= gap_tol < np.inf:
        raise ValueError("gap_tol must be finite and nonnegative")
    if method not in ("auto", "forward", "adjoint"):
        raise ValueError("unknown Cartesian differentiation method")
    if method == "adjoint" or (method == "auto" and hasattr(response, "pullback")):
        from .adjoint import nuclear
        m = response.m
        full = roots is None and pairs is None
        if full:
            roots = tuple(range(m))
            pairs = tuple((i, j) for i in roots for j in range(i+1, m))
        else:
            roots, pairs = _selection(m, roots, pairs)
        ref, fields, info = nuclear(response, s, max_mib, roots, pairs, external)
        result = _components(ref, fields, roots, pairs, full, external, s, gap_tol)
        return dict(result, info=info, backend=response.backend)
    if roots is not None or pairs is not None or not external:
        raise ValueError("target selection requires the adjoint response")
    if getattr(response, "xp", np) is not np:
        raise ValueError("the directional reference requires a CPU response")
    cap = workspace_bytes(np, max_mib)
    ref = solve(response.data, s=s, max_mib=max_mib)
    geom = (response.natm, 3)
    result = {k: ref[k] for k in ("energies", "vectors")}
    step = np.zeros(geom)
    cache = {}
    for i in np.ndindex(geom):
        step[i] = 1.
        tangent = response.direction(step)
        step[i] = 0.
        value = _observables(ref, _jvp(response.data, tangent, s, False, cap, cache), gap_tol)
        result["degenerate"] = value["degenerate"]
        for name in ("gradients", "mixing", "connection", "numerator", "nac",
                     "external_correction", "nac_pt1"):
            if name not in result:
                result[name] = np.empty(value[name].shape + geom)
            result[name][..., i[0], i[1]] = value[name]
    return result
