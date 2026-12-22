"""Directional derivatives of uncontracted and spin-scalar Krylov Dyall PT2.

Reference and orbitals are allowed to move. All derivatives use fixed
semicanonical and model frames at the point, including off-diagonal Fock
terms. Real, equal-weight, unfrozen, four-index input.
"""
from itertools import product, combinations_with_replacement
from math import factorial, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.sparse import csr_matrix, eye, kron
from pyscf import fci

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dyall
from dyall import check, coefficients, apply_strings, operators, plans
from response import kernel, divided, herm
from analytic.exterior import exterior, determinants, orbital_density
from scalar.krylov import orders


def _sparse(v, x):
    return (v @ x.reshape(len(x), -1)).reshape(x.shape)


def _kron_sum(a, b):
    return kron(a, eye(b.shape[0]), format='csr') + kron(eye(a.shape[0]), b, format='csr')


def _slots(matrices):
    k = csr_matrix((1, 1))
    for a in matrices:
        k = _kron_sum(k, a)
    return k


class _Spectrum:
    """Evaluate f(D-A)B and its analytic tangent with a separable external block."""

    def __init__(self, b, d, offset, e, s):
        self.s = s
        z, self.v = np.linalg.eigh(herm(d))
        self.b = self.v.T @ b
        self.x = offset[:, None, None] + z[None, :, None] - e[None, None, :]
        self.f = kernel(self.x, s)
        self.raw = self.f * self.b
        self.t = -(self.v @ self.raw)
        self.k = herm(b.reshape(-1, len(e)).T @ self.t.reshape(-1, len(e)))
        self.basis = b
        # Beyond the threshold, the derivative of the discarded exponential
        # is below FP64 roundoff. This branch uses a Sylvester action.
        self.rational = bool(np.min(s * self.x**2) >= 52.0)
        if not self.rational:
            x = self.x
            self.model = divided(x[:, :, :, None], x[:, :, None, :], s)

    def direction(self, db, dd, df, da):
        v, x, b = self.v, self.x, self.b
        u = v.T @ dd @ v
        if self.rational:
            dt = self.f * (v.T @ db - u @ self.raw - _sparse(df, self.raw) + self.raw @ da)
        else:
            dt = self.f * (v.T @ db) - np.einsum('erij,eri,ij->erj', self.model, b, da)
            for j in range(x.shape[2]):
                for start in range(0, len(v), 32):
                    sec = slice(start, start + 32)
                    # Keep the workspace for divided differences bounded.
                    step = max(1, 2000000 // (32 * len(v)))
                    for t in range(0, len(x), step):
                        sl = slice(t, t + step)
                        g = divided(x[sl, sec, j, None], x[sl, None, :, j], self.s)
                        dt[sl, sec, j] += np.einsum('ert,rt,et->er', g, u[sec], b[sl, :, j])
            adj = df.tocoo()
            step = max(1, 500000 // (x.shape[1] * x.shape[2]))
            for t in range(0, adj.nnz, step):
                sl = slice(t, t + step)
                l, r = adj.row[sl], adj.col[sl]
                y = divided(x[l], x[r], self.s) * b[r] * adj.data[sl, None, None]
                np.add.at(dt, l, y)
        dt = -(v @ dt)
        dk = herm(np.einsum('eri,erj->ij', db, self.t) + np.einsum('eri,erj->ij', self.basis, dt))
        return dt, dk


class _Source:
    """One ordered spin string for the classes with one to three external slots."""

    def __init__(self, ref, h, v, target, ops, cls):
        self.h, self.v, self.target, self.ops = h, v, target, ops
        self.plan = list(plans(ref.a, ref.p, h, v, ops, np))
        self.images = apply_strings(ref.a, ref.occ, target, ops, ref.c).reshape(len(ops), -1)
        self.coeff = coefficients(ref.fc, ref.g, cls.ih, cls.iv, self.plan, len(ops), np)
        self.b = (self.coeff @ self.images).reshape(len(self.coeff), -1, ref.m) / cls.scale
        self.d = ref.hact(target)
        self.cls = cls
        self.spec = None
        if not ref.order:
            self.spec = _Spectrum(self.b, self.d, cls.offset, ref.e, ref.s)

    def tangent(self, ref, dfc, dg, dc):
        dcimg = apply_strings(ref.a, ref.occ, self.target, self.ops, dc).reshape(self.images.shape)
        dv = coefficients(dfc, dg, self.cls.ih, self.cls.iv, self.plan, len(self.ops), np)
        return (dv @ self.images + self.coeff @ dcimg).reshape(self.b.shape) / self.cls.scale

    def physical(self, ref, x):
        # Adjoint of the isometric embedding into ordered external slots.
        # A projection in the enlarged space need not be antisymmetric in
        # free and retained slots. Sum both orientations before normalization.
        n = ref.n
        sign = np.ones(len(x))
        key, parts = [], []
        for spins, ids in [(self.h, self.cls.ih), (self.v, self.cls.iv)]:
            key.append(tuple(sorted(spins)))
            if len(spins) == 2:
                a, b = (ids[:, i] + n * spins[i] for i in range(2))
                sign *= np.sign(b - a)
                ids = np.stack([np.minimum(a, b) % n, np.maximum(a, b) % n], axis=1)
            parts.append(ids)
        use = sign != 0.0
        idx = np.ravel_multi_index(
            tuple(np.concatenate(parts, axis=1)[use].T), (n,) * (len(self.h) + len(self.v))
        )
        return tuple(key), idx, (x[use] * sign[use, None, None]) / self.cls.scale


class _Class:
    def __init__(self, ref, nh, nv):
        self.nh, self.nv = nh, nv
        self.scale = sqrt(factorial(nh) * factorial(nv))
        spaces = [np.arange(ref.p)] * nh + [np.arange(ref.o, ref.n)] * nv
        self.nfree = nf = len(spaces[0])
        self.m = ref.m
        idx = np.indices(tuple(map(len, spaces))).reshape(len(spaces), -1).T
        self.ih, self.iv = idx[:, :nh], idx[:, nh:] + ref.o
        self.offset = ref.eps[self.iv].sum(axis=1) - ref.eps[self.ih].sum(axis=1)
        self.free = (-1 if nh else 1) * ref.eps[spaces[0]]
        self.ret = self.offset.reshape(nf, -1)[0] - self.free[0]
        self.blocks = []
        for spins in product((0, 1), repeat=nh + nv):
            h, v = spins[:nh], spins[nh:]
            target = tuple(ref.occ[i] + h.count(i) - v.count(i) for i in (0, 1))
            if any(x < 0 or x > ref.a for x in target):
                continue
            ops = tuple(operators(ref.a, h, v))
            if ops:
                self.blocks.append(_Source(ref, h, v, target, ops, self))
        if not self.blocks:
            return
        if not ref.order:
            self.t = [q.spec.t for q in self.blocks]
            self.k = sum(q.spec.k for q in self.blocks)
            return
        self.b = b = self.stack([q.b for q in self.blocks])
        self.order = orders(ref.order, nh, nv)
        cols = b.shape[1]
        check(8 * (len(b) + cols * self.order) * cols * self.order < ref.limit, 'Krylov basis too large')
        self.av = np.tile(ref.e, nf)
        self.z = [b]
        for _ in range(1, self.order):
            u = self.z[-1]
            self.z.append(self.action(u) - u * self.av)
        z = np.hstack(self.z)
        self.q, self.r = np.linalg.qr(np.vstack((z, ref.eta * np.eye(z.shape[1]))), mode='reduced')
        self.y, self.tail = self.q[: len(b)], self.q[len(b) :]
        self.hy = self.action(self.y)
        self.hf = self.tail * np.tile(self.av, self.order)[:, None]
        d = self.y.T @ self.hy + self.tail.T @ self.hf
        self.spec = _Spectrum(self.free_view(self.y.T @ b), d, self.free, ref.e, ref.s)
        self.t = self.unstack(self.y @ self.matrix(self.spec.t))
        self.k = self.spec.k

    def matrix(self, x):
        return x.transpose(1, 0, 2).reshape(x.shape[1], -1)

    def free_view(self, x):
        return x.reshape(len(x), self.nfree, self.m).transpose(1, 0, 2)

    def stack(self, xs):
        return np.vstack([self.matrix(x.reshape(self.nfree, -1, self.m)) for x in xs])

    def unstack(self, z):
        start = 0
        out = []
        for q in self.blocks:
            end = start + len(self.ret) * len(q.d)
            out.append(self.free_view(z[start:end]).reshape(q.b.shape))
            start = end
        return out

    def action(self, z, dd=None, df=None):
        out = np.empty_like(z)
        start = 0
        for j, q in enumerate(self.blocks):
            end = start + len(self.ret) * len(q.d)
            w = z[start:end].reshape(len(self.ret), len(q.d), -1)
            if dd is None:
                value = q.d @ w + self.ret[:, None, None] * w
            else:
                value = dd[j] @ w + _sparse(df, w)
            out[start:end] = value.reshape(end - start, -1)
            start = end
        return out

    def direction(self, ref, da, dha, dfc, dg, dc, df):
        db = [q.tangent(ref, dfc, dg, dc) for q in self.blocks]
        dd = [dha[q.target] for q in self.blocks]
        f = [-df[: ref.p, : ref.p].T] * self.nh + [df[ref.o :, ref.o :]] * self.nv
        if not ref.order:
            ext = _slots(f)
            dx, dk = zip(*(q.spec.direction(b, h, ext, da) for q, b, h in zip(self.blocks, db, dd)))
            return dx, sum(dk)
        rest = _slots(f[1:])
        db = self.stack(db)
        dav = np.kron(np.eye(self.nfree), da)
        dz = [db]
        for u in self.z[:-1]:
            du = dz[-1]
            dz.append(self.action(du) + self.action(u, dd, rest) - du * self.av - u @ dav)
        w = np.hstack(dz)
        rhs = np.vstack((w, np.zeros_like(self.tail))) - self.q @ (self.y.T @ w)
        dq = solve_triangular(self.r.T, rhs.T, lower=True).T
        dy, dt = dq[: len(self.b)], dq[len(self.b) :]
        ddrive = dy.T @ self.b + self.y.T @ db
        dm = self.y.T @ self.action(self.y, dd, rest)
        dm += self.tail.T @ np.kron(np.eye(self.order), dav) @ self.tail
        dm += 2 * herm(dy.T @ self.hy + dt.T @ self.hf)
        dtp, dk = self.spec.direction(self.free_view(ddrive), dm, csr_matrix(f[0]), da)
        return self.unstack(dy @ self.matrix(self.spec.t) + self.y @ self.matrix(dtp)), dk

    def unpack(self, ref, xs, masks=False):
        merged = {}
        for q, x in zip(self.blocks, xs):
            key, idx, value = q.physical(ref, x)
            if key not in merged:
                h, v = key
                i, j = _indices(ref, h, v)
                flat = np.ravel_multi_index(tuple(np.hstack((i, j)).T), (ref.n,) * (len(h) + len(v)))
                merged[key] = (i, j, flat, np.zeros((len(i), len(q.d), self.m)), q.target)
            i, j, flat, arr, t = merged[key]
            check(t == q.target, 'spin packing error')
            np.add.at(arr, np.searchsorted(flat, idx), value)
        for (h, v), (i, j, flat, arr, target) in merged.items():
            if len(arr):
                yield ref.pack(target, h, v, i, j, arr, masks)


def _indices(ref, h, v):
    holes = dyall.external(np.arange(ref.p), h)
    virt = dyall.external(np.arange(ref.o, ref.n), v)
    return np.repeat(holes, len(virt), axis=0), np.tile(virt, (len(holes), 1))


class _Pair:
    def __init__(self, ref, spins):
        self.spin = spins
        self.ih, self.iv = _indices(ref, spins, spins)
        self.off = ref.eps[self.iv].sum(axis=1) - ref.eps[self.ih].sum(axis=1)
        self.v = self.values(ref.g)
        self.f = kernel(self.off, ref.s)
        self.x = -self.f * self.v
        self.k = np.eye(ref.m) * (self.v @ self.x)

    def values(self, g):
        i, j = self.ih.T
        a, b = self.iv.T
        y = g[a, i, b, j]
        return y - g[a, j, b, i] if self.spin[0] == self.spin[1] else y

    def direction(self, ref, df, dg):
        ext = exterior(df, self.spin, self.spin, ref.p, ref.o)
        dv = self.values(dg)
        if np.min(ref.s * self.off**2) >= 52.0:
            dx = -self.f * (dv + ext @ self.x)
        else:
            adj = ext.tocoo()
            coef = divided(self.off[adj.row], self.off[adj.col], ref.s)
            dx = -self.f * dv - np.bincount(
                adj.row, weights=adj.data * coef * self.v[adj.col], minlength=len(dv)
            )
        return dx, np.eye(ref.m) * (dv @ self.x + self.v @ dx)


def _close(h, g, p):
    return h + 2 * np.einsum('pqii->pq', g[:, :, :p, :p]) - np.einsum('piiq->pq', g[:, :p, :p, :])


def _jk(g, sl, dm):
    return np.einsum('pquv,vu->pq', g[:, :, sl, sl], dm) - 0.5 * np.einsum('puvq,vu->pq', g[:, sl, sl, :], dm)


def _normalize(x):
    z, w = np.linalg.eigh(herm(x.T @ x))
    check(z.min() > 0.9999999, 'lost model columns')
    return (w / np.sqrt(z)) @ w.T, z, w


class Surface:
    """Effective energy plus an explicitly normalized physical first-order graph."""

    def __init__(self, data, order=0, eta=1.0e-5, s=100.0, max_dim=500, max_mib=1024):
        self.n = len(data['h'])
        self.limit = max_mib * 2**20
        check(
            (order in ('balanced', 'extended') or (isinstance(order, (int, np.integer)) and 0 <= order <= 8))
            and 0 < eta < np.inf
            and 0 < s < np.inf
            and 0 < max_mib < np.inf,
            'bad parameters',
        )
        check(data['eri'].ndim == 4 and np.isrealobj(data['ci']), 'real dense input required')
        check(self.n <= 63 and 24 * self.n**4 <= self.limit, 'MO count or integral workspace exceeds limit')
        self.order, self.eta, self.s = order, eta, s
        self.data = data
        frame = {}
        (
            self.p,
            self.a,
            self.occ,
            self.fc,
            self.g,
            self.eps,
            self.ecore,
            cas,
            self.ga,
            self.c,
            self.e,
            self.u,
            self.residual,
        ) = dyall.prepare(**data, max_dim=max_dim, xp=np, contraction='full', frame=frame)
        self.m, self.o = len(self.e), self.p + self.a
        self.rot = frame['rotation']
        self.sl = slice(self.p, self.o)
        self.dim = max_dim
        self.cache = {self.occ: cas}
        self.dm = self.density(self.c)
        self.classes = []
        self.pairs = []
        # Estimate the maximum ordered occupancy before expanding any wave function.
        total = len(self.c)
        basis = 0
        for h, v in product(range(3), repeat=2):
            if h + v == 0 or h > 2 * self.p or v > 2 * (self.n - self.o):
                continue
            rows = 0
            for spins in product((0, 1), repeat=h + v):
                target = tuple(self.occ[i] + spins[:h].count(i) - spins[h:].count(i) for i in (0, 1))
                if all(0 <= x <= self.a for x in target):
                    if h + v == 4 and target != self.occ:
                        continue
                    rows += (
                        self.p**h
                        * (self.n - self.o) ** v
                        * dyall.dimension(self.a, target)
                        // (factorial(h) * factorial(v) if h + v == 4 else 1)
                    )
            total += rows
            if order and rows and h + v < 4:
                free = self.p if h else self.n - self.o
                width = orders(order, h, v) * free * self.m
                basis += 8 * (rows // free + width) * width
        check(
            total * 8 * (self.m * 7 + 4 * max(self.occ) + 4 * self.p) + 5 * basis < self.limit,
            'physical derivative workspace exceeds limit',
        )
        for h, v in product(range(3), repeat=2):
            if 0 < h + v < 4 and h <= 2 * self.p and v <= 2 * (self.n - self.o):
                cls = _Class(self, h, v)
                if cls.blocks:
                    self.classes.append(cls)
        if self.p and self.n > self.o:
            for spin in combinations_with_replacement((0, 1), 2):
                if spin[0] != spin[1] or (self.p >= 2 and self.n - self.o >= 2):
                    self.pairs.append(_Pair(self, spin))
        self.heff = np.diag(self.e + self.ecore) + sum(i.k for i in self.classes + self.pairs)
        self.energies, self.v = np.linalg.eigh(self.heff)
        self.masks, self.x = self.wave()
        self.norm, self.z, self.w = _normalize(self.x)
        self.states = self.x @ self.norm @ self.v
        self.rho = None

    def hact(self, target):
        if target not in self.cache:
            self.cache[target] = dyall.active_h(self.fc[self.sl, self.sl], self.ga, target, self.dim)
        return self.cache[target]

    def density(self, c):
        return (
            sum(
                fci.direct_spin1.trans_rdm1(a.copy(), b.copy(), self.a, self.occ)
                for a, b in zip(self.c.T, c.T)
            )
            / self.m
        )

    def pack(self, target, h, v, ih, iv, x, masks):
        key = h, v
        if key not in self._embed:
            self._embed[key] = determinants(self.n, self.p, self.a, self.occ, target, h, v, ih, iv)
        ids, sign = self._embed[key]
        return ids if masks else None, x.reshape(-1, self.m) * sign[:, None]

    def wave(self, tangent=None):
        base = tangent is None
        empty = np.zeros((1, 0), dtype=int)
        if base:
            self._embed = {}
        c = self.c if base else tangent['dc']
        rows = [self.pack(self.occ, (), (), empty, empty, c, base)]
        for j, q in enumerate(self.classes):
            rows.extend(q.unpack(self, q.t if base else tangent['cls'][j], base))
        for j, q in enumerate(self.pairs):
            x = q.x[:, None, None] * c
            if not base:
                x += tangent['pair'][j][:, None, None] * self.c
            rows.append(self.pack(self.occ, q.spin, q.spin, q.ih, q.iv, x, base))
        x = np.vstack([v for _, v in rows])
        return (np.vstack([k for k, _ in rows]), x) if base else x

    def direction(self, dh, deri, dci, denuc, gamma, min_gap=1.0e-7):
        """Return dHeff in input gauge, gradients, and numerator/NAC in final adiabatic gauge."""
        check(0 <= min_gap < np.inf, 'invalid threshold for the energy gap')
        p, o, sl, r = self.p, self.o, self.sl, self.rot
        dc = dci @ self.u
        check(np.linalg.norm(dc.T @ self.c + self.c.T @ dc) < 1.0e-8, 'invalid CI tangent')
        check(np.linalg.norm(gamma + gamma.T) < 1.0e-8, 'invalid MO tangent')
        dfc0 = _close(dh, deri, p)
        dec = denuc + np.trace((dh + dfc0)[:p, :p])
        dfc = r.T @ dfc0 @ r
        dg = deri[:, :o, :, :o]
        for mat in [r, r[:o, :o]] * 2:
            dg = np.tensordot(dg, mat, axes=(0, 0))
        d1 = self.density(dc)
        df = dfc + r.T @ (_jk(deri, sl, self.dm) + _jk(self.data['eri'], sl, d1 + d1.T)) @ r
        dha = {t: dyall.active_h(dfc[sl, sl], deri[sl, sl, sl, sl], t, self.dim) for t in self.cache}
        da = self.c.T @ dha[self.occ] @ self.c + 2 * herm(dc.T @ self.cache[self.occ] @ self.c)
        deriv = da + dec * np.eye(self.m)
        dxs, pairs = [], []
        for q in self.classes:
            dx, dk = q.direction(self, da, dha, dfc, dg, dc, df)
            dxs.append(dx)
            deriv += dk
        for q in self.pairs:
            dx, dk = q.direction(self, df, dg)
            pairs.append(dx)
            deriv += dk
        dx = self.wave(dict(dc=dc, cls=dxs, pair=pairs))
        # Differentiate the positive inverse square root without root-gap division.
        w, z, n = self.w, np.sqrt(self.z), self.norm
        metric = self.x.T @ dx
        factor = -1.0 / (z[:, None] * z[None, :] * (z[:, None] + z[None, :]))
        dn = w @ (factor * (w.T @ (metric + metric.T) @ w)) @ w.T
        conn = self.v.T @ (n @ (metric @ n + (self.x.T @ self.x) @ dn)) @ self.v
        if self.rho is None:
            self.rho = orbital_density(self.masks, self.states, self.n)
        conn += np.einsum('ijpq,pq->ij', self.rho, r.T @ gamma @ r)
        check(np.linalg.norm(conn + conn.T) < 1.0e-8, 'non-orthogonal graph tangent')
        gaps = self.energies[None, :] - self.energies[:, None]
        num = herm(self.v.T @ deriv @ self.v + conn * gaps)
        regular = np.abs(gaps) > min_gap
        nac = np.divide(num, gaps, out=np.full_like(num, np.nan), where=regular)
        np.fill_diagonal(nac, 0.0)
        grad = num.diagonal().copy()
        grad[np.any(~regular & ~np.eye(self.m, dtype=bool), axis=1)] = np.nan
        return dict(
            derivative=self.u @ deriv @ self.u.T, gradients=grad, numerator=num, nac=nac, connection=conn
        )


def nuclear(mc, displacements=None, *, min_gap=1.0e-7, **options):
    """Cartesian gradients and derivative couplings in the physical graph gauge.

    An optional sequence of (natm,3) directions avoids unused Cartesian solves.
    Undefined couplings and individual slopes at a degeneracy are NaNs.
    """
    from analytic import sacasscf

    response = sacasscf.prepare(mc)
    surface = Surface(response.data, **options)
    n = mc.mol.natm
    directions = np.eye(3 * n).reshape(-1, n, 3) if displacements is None else displacements
    rows = [surface.direction(**response.direction(v), min_gap=min_gap) for v in directions]
    check(rows, 'please supply at least one nuclear direction')
    out = {}
    for key in rows[0]:
        value = np.stack([r[key] for r in rows], axis=-1)
        out[key] = value.reshape(*value.shape[:-1], n, 3) if displacements is None else value
    return dict(**out, energies=surface.energies, info=response.info)
