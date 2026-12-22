"""Dense analytic equal-weight SA-CASSCF response for real, spin-pure molecular models.

Use prepare(mc) once, then call direction(velocities_in_bohr) on the returned object.
The model and the three orbital blocks have independent parallel-transport gauges.
"""
from pathlib import Path
import sys

import numpy as np
from pyscf import df, fci
from scipy import linalg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dyall


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _complete_eri(first):
    """Sum equivalent derivatives on the four chemists' ERI indices."""
    both = first + first.swapaxes(0, 1)
    return both + both.transpose(2, 3, 0, 1)


def _densities(left, right, core, active, electrons):
    """Symmetrized spin-summed transition densities in the occupied + active space."""
    t1, t2 = fci.direct_spin1.trans_rdm12(left.copy(), right.copy(), active, electrons)
    o = core+active
    closed = np.zeros((o, o))
    closed[:core, :core] = 2*np.eye(core)
    one = np.zeros_like(closed)
    one[core:, core:] = (t1+t1.T)*.5
    total = one + (left @ right)*closed
    product = np.einsum('ij,kl->ijkl', closed, total) + np.einsum('ij,kl->ijkl', one, closed)
    two = product - .5*product.transpose(0, 3, 2, 1)
    two[core:, core:, core:, core:] += .5*(t2+t2.transpose(1, 0, 3, 2))
    return total, two


def _fock(h, g, one, two):
    o = len(one)
    f = np.zeros_like(h)
    f[:, :o] = h[:, :o] @ one + np.einsum('pjkl,ijkl->pi', g[:, :o, :o, :o], two,
                                           optimize=True)
    return f


def _orbital_jacobian(h, g, one, two, rows, cols):
    # F[p,i] = h[p,j] D[i,j] + (pj|kl) Gamma[i,j,k,l].
    # Differentiate every integral index under C_MO -> C_MO (1+K).
    n, o = len(h), len(one)
    response = np.zeros((n, n, n, n))
    block = response[:, :o, :, :o]
    block[:] = np.einsum('pq,ij->piqj', h, one)
    block += np.einsum('pqkl,ijkl->piqj', g[:, :, :o, :o], two, optimize=True)
    block += np.einsum('pkql,ikjl->piqj', g[:, :o, :, :o], two+two.swapaxes(2, 3),
                       optimize=True)
    f = _fock(h, g, one, two)
    for p in range(n):
        response[p, :, :, p] += f.T
    packed = response[rows, cols]-response[cols, rows]
    return 2*(packed[:, rows, cols]-packed[:, cols, rows])


def _complement(c, active, electrons):
    """Resolve S² first, so unrelated spin multiplets never enter the linear solve."""
    eye = np.eye(len(c))
    ss = np.column_stack([fci.spin_op.contract_ss(v, active, electrons).ravel() for v in eye])
    spin = np.trace(c.T @ ss @ c)/c.shape[1]
    _check(np.linalg.norm(ss @ c-spin*c) < 1.e-8, 'model columns must have common pure spin')
    val, vec = np.linalg.eigh(ss)
    same = vec[:, abs(val-spin) < 1.e-8]
    return same @ linalg.null_space(c.T @ same), spin


class _Fitted:
    """Differentiate T V^-1 T^T with AO and auxiliary center derivatives."""
    def __init__(self, mc, data):
        aux = mc.with_df.auxmol
        self.mo = mc.mo_coeff
        n = self.mo.shape[1]
        self.aux_owner = np.repeat(np.arange(aux.natm), np.diff(aux.aoslice_by_atom()[:,2:],axis=1).ravel())
        metric = aux.intor('int2c2e')
        _check(not getattr(mc.with_df,'only_dfj',False) and aux.natm==mc.mol.natm and
               np.allclose(aux.atom_coords(),mc.mol.atom_coords()),'unmatched auxiliary centers')
        t = self.transform(df.incore.aux_e2(mc.mol,aux,aosym='s1'))
        self.u = linalg.cho_solve(linalg.cho_factor(metric),t.T)
        g = t @ self.u
        l = data['eri'].reshape(-1,n*n)
        _check(np.linalg.norm(g-l.T @ l) < 1.e-10*max(1.,np.linalg.norm(g)),
               'DF metric truncation or non-Coulomb factors')
        data['eri'] = g.reshape((n,)*4)
        self.ao, self.aux = (df.incore.aux_e2(mc.mol,aux,intor=op,comp=3,aosym='s1')
                             for op in ('int3c2e_ip1','int3c2e_ip2'))
        self.metric = aux.intor('int2c2e_ip1',comp=3)
        self.t = t

    def transform(self, a):
        n = self.mo.shape[1]
        return (self.mo.T @ a.transpose(2,0,1) @ self.mo).reshape(len(a[0,0]),n*n).T

    def derivative(self, v, vel, a):
        w = v[self.aux_owner]
        d = -np.einsum('px,xpqk->pqk',vel,self.ao)
        dt = self.transform(d+d.swapaxes(0,1)-np.einsum('kx,xpqk->pqk',w,self.aux))
        t = self.t.reshape(len(a),len(a),-1)
        pulay = np.einsum('pi,pjk->ijk',a,t,optimize=True)
        dt -= (pulay+pulay.swapaxes(0,1)).reshape(dt.shape)
        half = -np.einsum('kx,xkl->kl',w,self.metric)
        raw = (dt-self.u.T @ half) @ self.u
        return (raw+raw.T).reshape((len(a),)*4)


class _Response:
    def __init__(self, mc):
        _check(mc.converged, 'converged CAS required')
        _check(getattr(mc, 'frozen', None) is None, 'frozen orbital response is not implemented')
        self.mo, self.mol = mc.mo_coeff, mc.mol
        n = self.mol.nao_nr()
        _check(self.mo.shape == (n, n) and np.isrealobj(self.mo), 'complete real MO basis required')
        _check(n <= 64, 'dense four-index response is limited to 64 MOs')
        self.data = data = dyall.cas_input(mc)
        self.fit = _Fitted(mc,data) if getattr(mc,'with_df',None) else None
        self.a, self.p, self.occ = data['nact'], data['nclosed'], data['nelec']
        self.c = c = data['ci']
        h, g = data['h'], data['eri']
        self.m = m = c.shape[1]
        w = np.asarray(getattr(mc, 'weights', [1.]))
        _check(w.shape == (m,) and max(abs(w-1/m)) < 1.e-12, 'equal weights required')
        _check(np.isrealobj(c) and np.linalg.norm(c.T @ c-np.eye(m)) < 1.e-10,
               'orthonormal real CI columns required')
        _check(len(c) <= 500, 'dense same-spin response is limited to 500 determinants')
        self.q, spin = _complement(c, self.a, self.occ)
        hcas = self._active(h, g)
        self.model = c.T @ hcas @ c
        residual = np.linalg.norm(hcas @ c-c @ self.model)
        _check(residual < 1.e-7, 'not a spectral subspace of the CAS Hamiltonian')

        blocks = np.repeat([0, 1, 2], [self.p, self.a, n-self.p-self.a])
        self.rows, self.cols = np.where(blocks[:, None] > blocks[None, :])
        self.no = len(self.rows)
        nq = self.q.shape[1]
        _check(self.no+nq*m <= 2500, 'dense response has more than 2500 variables')
        densities = [_densities(v, v, self.p, self.a, self.occ) for v in c.T]
        self.dm = tuple(np.mean(parts, axis=0) for parts in zip(*densities))
        norm_g = np.linalg.norm(self._orbital_rhs(h, g, self.dm))
        _check(norm_g < 1.e-4, f'nonstationary SA orbital gradient {norm_g}')

        # CI tangents are dC=Q X. No internal rotation between model roots is solved.
        oo = _orbital_jacobian(h, g, *self.dm, self.rows, self.cols)
        oc = np.empty((self.no, nq, m))
        for k, u in enumerate(self.q.T):
            for j, v in enumerate(c.T):
                trans = _densities(u, v, self.p, self.a, self.occ)
                oc[:, k, j] = (2/m)*self._orbital_rhs(h, g, trans)
        oc = oc.reshape(self.no, nq*m)
        cc = (2/m)*(np.kron(self.q.T @ hcas @ self.q, np.eye(m))
                    - np.kron(np.eye(nq), self.model.T))
        self.matrix = np.block([[oo, oc], [oc.T, cc]])
        ranks = linalg.svdvals(self.matrix)
        if len(ranks):
            _check(ranks[-1] > 1.e-10*max(1., ranks[0]),
                   'singular orbital/CI response: check state or orbital space isolation')
            self.lu = linalg.lu_factor(self.matrix)
        self.info = dict(spin_squared=float(spin), orbital_variables=self.no, ci_variables=nq*m,
                         min_singular_value=float(ranks[-1]) if len(ranks) else None,
                         orbital_gradient=float(norm_g), ci_residual=float(residual))
        grad = mc._scf.nuc_grad_method()
        self.nuclear = grad.grad_nuc()
        hcore = grad.hcore_generator()
        self.core = np.array([hcore(i) for i in range(self.mol.natm)])
        self.owner = np.repeat(np.arange(self.mol.natm),
                               np.diff(self.mol.aoslice_by_atom()[:, 2:], axis=1).ravel())
        self.ip_s = self.mol.intor('int1e_ipovlp', comp=3)
        if self.fit is None:
            self.ip_g = self.mol.intor('int2e_ip1', comp=3, aosym='s1')

    def _active(self, h, g):
        p = self.p
        a = slice(p, p+self.a)
        f = (h + 2*np.einsum('pqii->pq', g[:, :, :p, :p])
             - np.einsum('piiq->pq', g[:, :p, :p, :]))
        return dyall.active_h(f[a, a], g[a, a, a, a], self.occ, len(self.c))

    def _orbital_rhs(self, h, g, dm):
        f = _fock(h, g, *dm)
        return 2*(f-f.T)[self.rows, self.cols]

    def _fixed(self, v):
        # In a square MO space dC_MO = C_MO (-A + gamma), A = C_MO^T <AO|dAO> C_MO.
        # This step takes gamma=0. All AO-center terms and the Pulay metric enter here.
        mo, h, g = self.mo, self.data['h'], self.data['eri']
        vel = v[self.owner]
        bra = -np.einsum('px,xpq->pq', vel, self.ip_s)
        a = mo.T @ bra.T @ mo
        dh = mo.T @ np.einsum('ax,axpq->pq', v, self.core) @ mo - a.T @ h-h @ a
        if self.fit is not None:
            return dh,self.fit.derivative(v,vel,a)
        dg = -np.einsum('px,xpqrs->pqrs', vel, self.ip_g)
        for _ in range(4):
            dg = np.tensordot(dg, mo, axes=(0, 0))
        dg -= np.tensordot(a.T, g, axes=(1, 0))
        return dh, _complete_eri(dg)

    def direction(self, displacements):
        """Analytic directional derivatives for a Cartesian (natom, 3) vector in bohr."""
        v = np.asarray(displacements, dtype=float)
        _check(v.shape == (self.mol.natm, 3) and np.isfinite(v).all(), 'invalid displacements')
        dh, dg = self._fixed(v)
        bo = self._orbital_rhs(dh, dg, self.dm)
        bc = (2/self.m)*(self.q.T @ self._active(dh, dg) @ self.c)
        b = np.concatenate((bo, bc.ravel()))
        y = linalg.lu_solve(self.lu, -b) if len(b) else b
        error = np.linalg.norm(self.matrix @ y+b)
        _check(error < 1.e-10*max(1., np.linalg.norm(b)), 'inaccurate response solve')
        self.info['last_solve_residual'] = float(error)
        gamma = np.zeros_like(dh)
        gamma[self.rows, self.cols] = y[:self.no]
        gamma = gamma-gamma.T
        h, g = self.data['h'], self.data['eri']
        dh += gamma.T @ h+h @ gamma
        dg += _complete_eri(np.tensordot(gamma.T, g, axes=(1, 0)))
        dc = self.q @ y[self.no:].reshape(self.q.shape[1], self.m)
        return dict(dh=dh, deri=dg, dci=dc, denuc=float(np.sum(v*self.nuclear)), gamma=gamma)


def prepare(mc):
    """Prepare integral derivatives and factor the stationary equal-weight response once."""
    return _Response(mc)
