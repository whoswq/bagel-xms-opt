"""MO integral and reference-CI cotangents for real analytic.pt.Surface."""
import numpy as np
from pyscf import fci

import dyall
from analytic import pt
from analytic.exterior import orbital_density
from response import herm
from .contraction import reverse_class, reverse_pair


def symmetrize(g):
    """Orthogonal projection onto chemists' ERI symmetry."""
    g = (g + g.swapaxes(0, 1)) * 0.5
    g = (g + g.swapaxes(2, 3)) * 0.5
    return (g + g.transpose(2, 3, 0, 1)) * 0.5


def _graph(ref, seed):
    """Transpose of the orthonormal graph connection at fixed adiabatic axes."""
    g = seed * (ref.energies[None, :] - ref.energies[:, None])
    if not np.any(g):
        return np.zeros_like(ref.x), np.zeros_like(ref.rot)
    if ref.rho is None:
        ref.rho = orbital_density(ref.masks, ref.states, ref.n)
    gamma = ref.rot @ np.einsum('ij,ijpq->pq', g, ref.rho) @ ref.rot.T

    # Gamma = N X^T dX N + N G dN, N = G^-1/2 and G = X^T X.
    n, z, w = ref.norm, np.sqrt(ref.z), ref.w
    a = ref.v @ g @ ref.v.T
    n_bar = (ref.x.T @ ref.x) @ n @ a
    factor = -1 / (z[:, None] * z[None, :] * (z[:, None] + z[None, :]))
    metric = w @ (factor * (w.T @ herm(n_bar) @ w)) @ w.T
    return ref.x @ (n @ a @ n + 2 * metric), gamma


def _canonical(ref, x_bar):
    """Undo Surface.wave's determinant phases in the forward packing order."""
    blocks = {}
    start = 0
    for key, (_, phase) in ref._embed.items():
        end = start + len(phase)
        blocks[key] = x_bar[start:end] * phase[:, None]
        start = end
    dyall.check(start == len(x_bar), 'incomplete wave adjoint')
    return blocks


def _ordered(ref, cls, blocks):
    """Pull back the signed sum over equivalent slot permutations."""
    out, index = [], {}
    for src in cls.blocks:
        key = tuple(sorted(src.h)), tuple(sorted(src.v))
        dims = (ref.n,) * (cls.nh + cls.nv)
        if key not in index:
            i, j = pt._indices(ref, *key)
            index[key] = np.ravel_multi_index(tuple(np.hstack((i, j)).T), dims)
        sign = np.ones(len(src.b))
        parts = []
        for spin, ids in ((src.h, cls.ih), (src.v, cls.iv)):
            if len(spin) == 2:
                x, y = (ids[:, j] + ref.n * spin[j] for j in range(2))
                sign *= np.sign(y - x)
                ids = np.column_stack((np.minimum(x, y) % ref.n, np.maximum(x, y) % ref.n))
            parts.append(ids)
        use = sign != 0
        dest = np.ravel_multi_index(tuple(np.hstack(parts)[use].T), dims)
        if not use.any():
            out.append(np.zeros_like(src.b))
            continue
        values = blocks[key].reshape(len(index[key]), len(src.d), ref.m)
        buf = np.zeros_like(src.b)
        buf[use] = values[np.searchsorted(index[key], dest)] * sign[use, None, None] / cls.scale
        out.append(buf)
    return out


def _source(ref, src, b_bar, fc_bar, g_bar, c_bar):
    """B = V O C. Reverse the integral plan and sparse creation/annihilation maps."""
    w = b_bar.reshape(len(src.coeff), -1) / src.cls.scale
    v_bar = w @ src.images.T
    for col, cr, de, direct, exchange in src.plan:
        left = [i[:, None] for i in src.cls.iv.T] + cr
        right = [i[:, None] for i in src.cls.ih.T] + de
        values = v_bar[:, col]
        if len(left) == 1:
            np.add.at(fc_bar, (left[0], right[0]), values)
        else:
            i, j = left
            k, ell = right
            if direct:
                np.add.at(g_bar, (i, k, j, ell), values)
            if exchange:
                np.add.at(g_bar, (i, ell, j, k), -values)

    images_bar = (src.coeff.T @ w).reshape(-1, ref.m)
    rows, col, phase = dyall.cached_action(ref.a, ref.occ, src.target, src.ops)
    np.add.at(c_bar, col, phase[:, None] * images_bar[rows])


def _active(ref, active, fc_bar, g_bar):
    """Transpose <L,dH_act> using spin-summed one- and two-body transition densities."""
    one, two = np.zeros_like(ref.dm), np.zeros_like(ref.ga)
    for occ, a in active.items():
        if sum(occ) == 0:
            continue
        links = tuple(fci.cistring.gen_linkstr_index(range(ref.a), n) for n in occ)
        for row, unit in zip(herm(a), np.eye(len(a))):
            t1, t2 = fci.direct_spin1.trans_rdm12(row, unit, ref.a, occ, link_index=links)
            one += t1
            two += 0.5 * t2
    fc_bar[ref.sl, ref.sl] += one
    g_bar[(ref.sl,) * 4] += two


def _integrals(ref, fc_bar, g_bar, c_bar, f_bar, e_bar):
    """Undo the shared semicanonical frame, SA Fock and closed-shell elimination."""
    sl, r, o, p = ref.sl, ref.rot, ref.o, ref.p
    g = np.zeros_like(ref.data['eri'])
    for mat in [r.T, r[:o, :o].T] * 2:
        g_bar = np.tensordot(g_bar, mat, axes=(0, 0))
    g[:, :o, :, :o] = g_bar

    # F = F_core + J(dm) - K(dm)/2; dm = sum_I gamma_II / m.
    df = r @ herm(f_bar) @ r.T
    g[:, :, sl, sl] += np.einsum('pq,vu->pquv', df, ref.dm)
    g[:, sl, sl, :] -= 0.5 * np.einsum('pq,vu->puvq', df, ref.dm)
    eri = ref.data['eri']
    dm_bar = np.einsum('pq,pquv->vu', df, eri[:, :, sl, sl])
    dm_bar -= 0.5 * np.einsum('pq,puvq->vu', df, eri[:, sl, sl, :])
    op = dyall.active_h(herm(dm_bar), np.zeros_like(ref.ga), ref.occ, ref.dim)
    c_bar += (2 / ref.m) * (op @ ref.c)
    fc = r @ herm(fc_bar) @ r.T + df
    fc[:p, :p] += np.eye(p) * e_bar
    for i in range(p):
        g[:, :, i, i] += 2 * fc
        g[:, i, i, :] -= fc
    h = fc
    h[:p, :p] += np.eye(p) * e_bar
    return dict(dh=herm(h), deri=symmetrize(g), dci=c_bar @ ref.u.T, denuc=e_bar)


def _extra(ref, w, callback):
    if callback is None:
        return {}
    values = callback(ref, w.copy())
    shapes = dict(
        x=ref.x.shape,
        f=ref.fc.shape,
        fc=ref.fc.shape,
        dh=ref.fc.shape,
        deri=(ref.n,) * 4,
        dci=ref.c.shape,
        denuc=(),
        gamma=ref.rot.shape,
    )
    for key, val in values.items():
        dyall.check(
            key in shapes and np.shape(val) == shapes[key] and np.isrealobj(val) and np.isfinite(val).all(),
            f'invalid extra adjoint for {key}',
        )
    return values


def pullback(ref, weight, *, extra=None):
    """Return cotangents matching Surface.direction for an adiabatic numerator seed.

    Their dot product with a physical real tangent equals sum(weight * numerator).
    The seed is constant at the central geometry. No derivative of a root vector or
    inverse difference of adiabatic energies is taken.

    For an additional effective Hamiltonian contribution, update ref.heff,
    ref.energies, ref.v, ref.states and invalidate ref.rho beforehand.
    extra(ref, w) supplies any additional cotangents for that contribution,
    w = ref.v @ sym(weight) @ ref.v.T. Accepted dictionary keys are x (physical
    graph before normalization), f and fc (semicanonical SA and core Fock), or
    dh, deri, dci, denuc and gamma in the original Surface.direction frames.
    """
    seed = np.asarray(weight)
    dyall.check(
        seed.shape == (ref.m, ref.m) and np.isrealobj(seed) and np.isfinite(seed).all(),
        'invalid real numerator weight',
    )
    seed = herm(seed)
    w = herm(ref.v @ seed @ ref.v.T)
    trace = np.trace(seed)
    added = _extra(ref, w, extra)
    x_bar, gamma = _graph(ref, seed)
    if 'x' in added:
        x_bar += added['x']
    blocks = _canonical(ref, x_bar)
    c_bar = blocks[(), ()].copy()
    fc_bar, g_bar = np.zeros_like(ref.fc), np.zeros_like(ref.g)
    a_bar, f_bar = w.copy(), np.zeros_like(ref.fc)
    if 'f' in added:
        f_bar += added['f']
    if 'fc' in added:
        fc_bar += added['fc']
    active = {t: np.zeros_like(a) for t, a in ref.cache.items()}

    for cls in ref.classes:
        t_bar = _ordered(ref, cls, blocks)
        sources, a = reverse_class(ref, cls, w, t_bar, active, f_bar)
        a_bar += a
        for src, b in zip(cls.blocks, sources):
            _source(ref, src, b, fc_bar, g_bar, c_bar)
    for pair in ref.pairs:
        x = blocks[pair.spin, pair.spin].reshape(len(pair.x), len(ref.c), ref.m)
        c_bar += np.einsum('e,eai->ai', pair.x, x)
        reverse_pair(ref, pair, trace, np.einsum('eai,ai->e', x, ref.c), g_bar, f_bar)

    # A = C^T H_act C. Include both bra and ket changes.
    active[ref.occ] += ref.c @ a_bar @ ref.c.T
    c_bar += 2 * ref.cache[ref.occ] @ ref.c @ a_bar
    _active(ref, active, fc_bar, g_bar)
    cot = dict(**_integrals(ref, fc_bar, g_bar, c_bar, f_bar, trace), gamma=gamma)
    for key in cot:
        if key in added:
            cot[key] += added[key]
    if 'dh' in added:
        cot['dh'] = herm(cot['dh'])
    if 'deri' in added:
        cot['deri'] = symmetrize(cot['deri'])
    return cot
