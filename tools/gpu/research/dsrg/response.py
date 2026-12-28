# SPDX-License-Identifier: GPL-3.0-or-later
"""Coupled orbital and CI response of real equal-weight singlet references."""
import numpy as np
from scipy import linalg

from .cas_reference import (Reference, from_orbitals, reference, SingletAverage,
                            _check, _occupied, _partial, _potential)
from .cp_nuclear import Nuclear
from .cp_workspace import Work
from .cp_iterative import Mixed, Projected
from .cp_adjoint import pullback
from .cp_linear import factor

__all__ = ["Reference", "Response", "reference", "from_orbitals", "prepare"]


def _fock(xp, h, g, dm):
    one, two = dm
    f = xp.zeros_like(h)
    f[:, :len(one)] = h[:, :len(one)] @ one + g.reshape(len(h), -1) @ two.reshape(len(one), -1).T
    return f


def _cumulant_tensor(xp, h, b, one, two, p):
    """Separate D_ij D_kl - D_il D_kj / 2 from the occupied two-RDM.

    The residual is entirely active. Both products of one-RDMs collapse
    into the usual Fock field and two Gram products with B D and D B D.
    The four-index contraction then runs over a^2 instead of o^2 pairs.
    """
    n, o, q = len(h), len(one), len(b)
    bo = b[:, :, :o]
    d = bo @ one
    j = b[:, :o, :o].reshape(q, -1) @ one.ravel()
    f = h+(j @ b.reshape(q, -1)).reshape(n, n)
    f -= .5*(d.transpose(1, 0, 2).reshape(n, -1) @ bo.transpose(1, 0, 2).reshape(n, -1).T)
    dd = (one @ d[:, :o, :]).reshape(q, -1)
    direct = b.reshape(q, -1).T @ dd
    direct *= -.5
    tensor = direct.reshape(n, n, o, o)
    tensor += f[:, :, None, None]*one
    del dd, direct
    z = d.reshape(q, -1)
    x = (z.T @ z).reshape(n, o, n, o).transpose(0, 2, 1, 3)
    tensor += 2*x
    tensor -= .5*x.swapaxes(2, 3)
    del x, d, z
    r = one[p:, p:]
    pair = r[:, :, None, None]*r
    cumulant = two[p:, p:, p:, p:]-pair+.5*pair.transpose(0, 3, 2, 1)
    tensor[:, :, p:, p:] += _density_tensor(xp, None, b, r, cumulant, start=p)
    return tensor


def _density_tensor(xp, h, b, one, two, start=0):
    n, o, aux = b.shape[1], len(one), len(b)
    sl = slice(start, start+o)
    coulomb = b.reshape(aux, -1).T @ b[:, sl, sl].reshape(aux, -1)
    tensor = (coulomb @ two.reshape(o*o, o*o).T).reshape(n, n, o, o)
    del coulomb
    if h is not None:
        tensor += h[:, :, None, None]*one
    bo = b[:, :, sl].reshape(aux, -1)
    x = bo.T @ bo
    exchange = x.reshape(n, o, n, o).transpose(0, 2, 1, 3).reshape(n*n, o*o)
    del x
    w = (two+two.swapaxes(2, 3)).transpose(0, 2, 1, 3).reshape(o*o, o*o)
    tensor += (exchange @ w.T).reshape(n, n, o, o)
    return tensor


def _orbital_hessian(xp, h, b, g, dm, rows, cols, p):
    """Differentiate 2(F-F^T) in independent rotation coordinates.

    Only the integral blocks (pq|kl) and (pk|ql) with k,l occupied are formed.
    The first free Fock index contributes delta_pj F_qi separately.
    """
    one, two = dm
    o = len(one)
    if p and o**2 > 2*(o-p)**2:
        tensor = _cumulant_tensor(xp, h, b, one, two, p)
    else:
        tensor = _density_tensor(xp, h, b, one, two)
    f = _fock(xp, h, g, dm)
    # In common exponential coordinates d_X d_Y exp(K) at K=0 is
    # (XY+YX)/2. The two orders give F and F.T in the delta term.
    # Differentiating a moving-frame gradient instead adds a Lie bracket
    # proportional to the residual orbital force. Check that force separately.
    f = .5*(f+f.T)
    result = xp.zeros((len(rows), len(rows)))
    # Forward indices have an occupied second slot. Among their transposes
    # only the initial active/closed block has both slots occupied.
    axes = [(rows, cols, 1., len(rows)), (cols, rows, -1., (o-p)*p)]
    for p, i, sign, l in axes:
        for q, j, s, r in axes:
            result += sign*s*(p[:, None] == j)*f[q, i[:, None]]
            if l and r:
                result[:l, :r] += sign*s*tensor[p[:l, None], q[:r], i[:l, None], j[:r]]
    return 2*result


def _rotate(a, x):
    return x.T @ a + a @ x


class Response:
    """One equal-weight CP factorization shared by all directions and adjoints."""
    def __init__(self, point, xp=np, max_mib=None, integral_backend="auto"):
        self.data = d = point.data
        self.xp, self.mol, self.natm = xp, point.mol, point.mol.natm
        self.p, self.k = p, k = d['nclosed'], d['nfrozen']
        self.o = o = p+d['nact']
        self.a = a = slice(p, o)
        self.m = m = d['ci'].shape[1]
        n = len(d['h1'])
        _check((point.mc is None or point.mc.converged) and point.mo.shape == (n, n) and
               np.linalg.norm(d['ci'].T @ d['ci'] - np.eye(m)) < 1.e-10, "invalid CSF reference")
        blocks = np.repeat(np.arange(3), [p, o-p, n-o])
        rows, cols = np.where(blocks[:, None] > blocks[None, :])
        self.no = no = len(rows)
        nd = no + m*(len(d['ci'])-m)
        limit = point.max_mib if max_mib is None else max_mib
        self.work = work = Work(xp, point, nd, o, limit)
        self.info = work.info
        self.info.update(df_backend=point.df_backend, df_skew=d.get('df_skew'))
        self.backend = self.info['backend']
        self.rows, self.cols = work.load(rows), work.load(cols)
        self.h, self.b, self.c = h, b, c = tuple(work.load(d[t]) for t in ('h1', 'df', 'ci'))
        self.device_data = dict(d, h1=h, df=b, ci=c)
        self.solver = point.solver
        if xp is not np:
            if self.solver.xp is not xp:
                self.solver = SingletAverage(d['nact'], d['nelec_active'], m,
                                             self.info['budget_bytes']//2**20, xp)
            self.info["graph_bytes"] = sum(x.nbytes for x in self.solver.hamiltonian.op.csr)
        g = _partial(b, o)
        if work.projected:
            hc = self._action(h, g)
        else:
            self.q = q = (linalg.null_space(c.T) if xp is np else
                          xp.ascontiguousarray(xp.linalg.qr(c, mode="complete")[0][:, m:]))
            ha = self._active(h, g)
            hc = ha @ c
        model = c.T @ hc
        residual = float(xp.linalg.norm(hc - c @ model))
        _check(residual < 1.e-7, "reference is not a CAS spectral subspace")
        self.dm = _occupied(self.solver.make_rdm12(c), p, xp=xp)
        norm = float(xp.linalg.norm(self._rhs(h, g, self.dm)))
        _check(norm < 1.e-6, f"nonstationary SA orbital gradient {norm}")
        if 0 < k < p:
            f = h[:p, :p]+_potential(g, self.dm[0], p, xp)
            eps = xp.diag(f)
            _check(float(xp.linalg.norm(f-xp.diag(eps))) < 1.e-8 and
                   float(eps[k]-eps[k-1]) > 1.e-8, "invalid frozen orbital boundary")
            self.gap = eps[None, k:p]-eps[:k, None]
            self.frozen = g[:k, k:p, a, a]-.5*g[:k, a, a, k:p].transpose(0, 3, 1, 2)

        # dCI = Q X projects away all rotations among the model roots.
        # Neither CP block divides by any internal CAS root gap.
        oo = _orbital_hessian(xp, h, b, g, self.dm, self.rows, self.cols, p)
        _check(float(xp.linalg.norm(oo-oo.T)) < 1.e-8, "asymmetric orbital Hessian")
        self.info.update(orbital_variables=no, ci_variables=nd-no, orbital_gradient=norm,
                         ci_residual=residual)
        self.mixed = None
        if work.projected:
            self.linear = Projected(self, oo, h, g, model)
            self.tr1 = self.linear.mixed.t1
        else:
            if work.contract_first:
                self.mixed = Mixed(self, self.solver.hamiltonian, h, g)
                self.tr1, mixed = self.mixed.restrict(q)
            else:
                self.tr1, self.tr2 = self.solver.cross(q, c)
                mixed = self._cross_block(h, g) if nd > no else xp.empty((no, 0))
            self.linear = factor(xp, oo, mixed, q.T @ ha @ q, model, work)
            del ha, mixed
        del g, model, oo
        self.integrals = Nuclear(point, work, integral_backend)
        self.info['setup_h2d_bytes'] = self.info['h2d_bytes']

    def _closed_field(self, h, g):
        xp, a, p = self.xp, self.a, self.p
        if not p:
            return h[:, a]
        return (h[:, a]+2*xp.einsum('pqii->pq', g[:, a, :p, :p])
                - xp.einsum('piiq->pq', g[:, :p, :p, a]))

    def _active(self, h, g):
        a = self.a
        return self.solver.matrix(self._closed_field(h, g)[a], g[a, a, a, a])

    def _action(self, h, g):
        a = self.a
        return self.solver.hamiltonian.bind(self._closed_field(h, g)[a], g[a, a, a, a])(self.c)

    def project(self, ci):
        if self.work.projected:
            return ci-self.c @ (self.c.T @ ci)
        return self.q.T @ ci

    def rdm2(self, v):
        if self.work.projected:
            return self.linear.mixed.two(self.linear.op, v)
        if self.mixed is not None:
            x = self.q @ v.reshape(len(v), self.q.shape[1], self.m)
            return self.mixed.two(self.solver.hamiltonian, x.reshape(len(v), -1))
        return (v @ self.tr2.reshape(-1, v.shape[1]).T).reshape((len(v),)+(self.o-self.p,)*4)

    def _rhs(self, h, g, dm):
        f = _fock(self.xp, h, g, dm)
        return (2*(f-f.T))[self.rows, self.cols]

    def _cross_block(self, h, g):
        """Derivative of the orbital gradient in all CI variables at once."""
        xp, a, p = self.xp, self.a, self.p
        n, r, v = len(h), len(self.tr1), self.tr1.shape[-1]
        f = xp.empty((n, self.o, v))
        if p:
            j = 2*g[:, :p, a, a]-g[:, a, a, :p].transpose(0, 3, 1, 2)
            f[:, :p] = j.reshape(n, p, -1) @ self.tr1.reshape(r*r, v)
        f[:, a] = (self._closed_field(h, g) @ self.tr1.transpose(1, 0, 2).reshape(r, -1)
                   + g[:, a, a, a].reshape(n, -1) @ self.tr2.transpose(
                       1, 2, 3, 0, 4).reshape(r**3, -1)).reshape(n, r, v)
        out = f[self.rows, self.cols]
        end = r*p
        if end:
            out[:end] -= f[self.cols[:end], self.rows[:end]]
        return (4/self.m)*out

    def _solve(self, rhs, transpose=False, diagnostic=None):
        """Solve H Z = -R or H^T Z = -R with one column per seed."""
        xp = self.xp
        if not len(rhs):
            self.info['last_solve_residual'] = 0.
            if diagnostic is not None:
                diagnostic[:] = 0.
            return rhs
        if self.work.projected:
            rhs = xp.concatenate((rhs[:self.no], self.linear.project(rhs[self.no:])))
        z = self.linear.solve(-rhs, transpose)
        err = self.linear.action(z, transpose) + rhs
        if xp is not np and not self.work.projected:
            z -= self.linear.solve(err, transpose)
            err = self.linear.action(z, transpose) + rhs
        norm = xp.linalg.norm(err, axis=0)
        scaled = norm / xp.maximum(1., xp.linalg.norm(rhs, axis=0))
        if diagnostic is None:
            _check(float(scaled.max()) < 1.e-10, "CP residual exceeds tolerance")
            self.info['last_solve_residual'] = float(norm.max())
        else:
            # The reverse path checks all RHS panels with one host read.
            diagnostic[0], diagnostic[1] = norm.max(), scaled.max()
        self.info['solves'] += 1
        return z

    def direction(self, v):
        """Nuclear tangent for (natm,3) Cartesian velocities in bohr."""
        xp = self.xp
        v = self.work.load(v, 'seed')
        _check(v.shape == (self.natm, 3) and v.dtype.kind in "fiu" and bool(xp.isfinite(v).all()),
               "expected finite real nuclear displacements of shape (natm,3)")
        v = v.astype(float, copy=False)
        dh, db, dl, a = self.integrals.explicit(v)
        dh -= _rotate(self.h, a)
        db -= _rotate(self.b, a)
        db -= (dl @ self.b.reshape(len(dl), -1)).reshape(self.b.shape)
        dg = _partial(self.b, self.o, db)
        bo = self._rhs(dh, dg, self.dm)
        bc = (2/self.m)*self.project(self._action(dh, dg))
        rhs = xp.concatenate((bo, bc.ravel()))
        z = self._solve(rhs[:, None])[:, 0]
        gamma = xp.zeros_like(dh)
        gamma[self.rows, self.cols] = z[:self.no]
        gamma -= gamma.T.copy()
        dc = z[self.no:].reshape(bc.shape)
        if not self.work.projected:
            dc = self.q @ dc
        dh += _rotate(self.h, gamma)
        db += _rotate(self.b, gamma)
        k, p = self.k, self.p
        if 0 < k < p:
            # The SA optimization has no inactive-inactive equation. Impose
            # the frozen/remaining inactive Fock partition at first order.
            d1 = 2*self.solver.transition(dc, self.c)[0]
            df = dh[:p, :p]+_potential(_partial(self.b, self.o, db), self.dm[0], p, xp)
            df[:k, k:p] += xp.einsum('ijkl,kl->ij', self.frozen, d1)
            x = xp.zeros_like(dh)
            x[:k, k:p] = df[:k, k:p]/self.gap
            x -= x.T.copy()
            gamma += x
            dh += _rotate(self.h, x)
            db += _rotate(self.b, x)
        dn = xp.sum(v*self.integrals.enuc)
        return dict(h1=dh, df=db, ci=dc, enuc=float(dn) if xp is np else dn, connection=gamma)

    def pullback(self, adjoint, *, overwrite=False, symmetric=False):
        """Return all Cartesian derivatives for one or more upstream seeds.

        Values have the corresponding direction() output shape with optional
        common leading batch dimensions. Omitted fields are zero. Contractions
        use full arrays, without symmetry weights. The result resides on xp.
        overwrite permits consuming caller-owned h1 and df buffers. symmetric
        indicates that those two seeds are symmetric in their last two axes.
        """
        return pullback(self, adjoint, overwrite=overwrite, symmetric=symmetric)


def prepare(point, *, backend="cpu", max_mib=None, integral_backend="auto"):
    """Factor CP once. integral_backend selects the three-center derivatives."""
    if integral_backend not in ("cpu", "auto", "cuda"):
        raise ValueError("unknown integral_backend")
    if integral_backend == "cuda" and backend != "cuda":
        raise ValueError("explicit CUDA integrals require backend='cuda'")
    if backend not in ("cpu", "cuda", "auto"):
        raise ValueError("unknown backend")
    if point.df_backend == "cuda":
        if backend == "cpu":
            raise ValueError("use backend='cuda' for device DF factors")
        backend = "cuda"
    if backend == "cpu":
        return Response(point, np, max_mib)
    try:
        import cupy as cp
        if not cp.cuda.runtime.getDeviceCount():
            raise RuntimeError("no CUDA device")
    except (ImportError, RuntimeError, OSError) as err:
        if backend == "cuda":
            raise
        reason = str(err)
    else:
        try:
            return Response(point, cp, max_mib, integral_backend)
        except (MemoryError, cp.cuda.memory.OutOfMemoryError) as err:
            if backend == "cuda":
                raise
            reason = str(err)
        cp.get_default_memory_pool().free_all_blocks()
    out = Response(point, np, max_mib)
    out.info['fallback'] = reason
    return out
