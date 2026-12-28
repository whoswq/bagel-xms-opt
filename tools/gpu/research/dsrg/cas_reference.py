# SPDX-License-Identifier: GPL-3.0-or-later
"""Equal-weight singlet reference, GUGA transitions and differentiable DF gauge."""
from copy import copy
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy import linalg

from ..nevpt2.invariant.csf import graph
from .density import operator_plan


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _budget(words, max_mib):
    if words * 8 > max_mib * 2**20:
        raise MemoryError("dense CSF reference/response exceeds the working memory limit")


class SingletAverage:
    """Present a scalar, equally weighted orbital objective to mc1step."""
    nroots = 1
    converged = True

    def __init__(self, a, ne, roots, max_mib, xp=np):
        space = graph.Space(a, ne)
        self.xp = xp
        self.a, self.ne, self.roots, self.d = a, ne, roots, len(space)
        _check(1 <= roots <= self.d, "invalid number of singlet roots")
        self.max_mib = max_mib
        # A GUGA action only needs a panel. The number of columns of the
        # identity or the transition operator does not set a memory floor.
        unit = a*a*self.d
        _budget(4*unit*roots, max_mib)
        panel = min(self.d, a*a*roots, max(1, int(max_mib*2**20)//(24*8*unit)))
        self.hamiltonian = copy(operator_plan(a, ne, xp)[0])
        self.hamiltonian.cap = 3*8*a*a*self.d*panel

    def matrix(self, h, g):
        _budget(4*self.d**2+self.hamiltonian.cap//8, self.max_mib)
        return self.hamiltonian.bind(h, g)(self.xp.eye(self.d))

    def kernel(self, h1, eri, norb, nelec, ci0=None, ecore=0., **kwargs):
        from pyscf import ao2mo
        _check(norb == self.a and tuple(nelec) == (self.ne//2,)*2,
               "inconsistent singlet CAS dimensions")
        h = self.matrix(h1, ao2mo.restore(1, eri, norb))
        self.energies, c = np.linalg.eigh(h)
        self.energies += ecore
        return self.energies[:self.roots].mean(), c[:, :self.roots].copy()

    approx_kernel = kernel

    def transition(self, left, right):
        """Mean of symmetrized transitions between corresponding columns."""
        a = self.a
        x = self.hamiltonian.op(left).reshape(a, a, -1)
        y = x if left is right else self.hamiltonian.op(right).reshape(a, a, -1)
        one = (y @ left.ravel()) / left.shape[1]
        two = (x.swapaxes(0, 1).reshape(a*a, -1) @ y.reshape(a*a, -1).T).reshape((a,)*4)
        two /= left.shape[1]
        for q in range(a):
            two[:, q, q, :] -= one
        return (one+one.T)*.5, (two+two.transpose(1, 0, 3, 2))*.5

    def make_rdm12(self, ci, *args, **kwargs):
        return self.transition(ci, ci)

    def make_rdm1(self, ci, *args, **kwargs):
        y = self.hamiltonian.op(ci).reshape(self.a, self.a, -1)
        d = (y @ ci.ravel())/ci.shape[1]
        return (d+d.T)*.5

    def cross(self, q, c):
        """All symmetrized complement/model transition densities in one pass.

        Last index enumerates rows of X in dC = Q X, then the model columns.
        Store only the active densities. Closed spectators enter the Fock
        contractions and their transposes explicitly.
        """
        xp, a, d = self.xp, self.a, self.d
        r, m = q.shape[1], c.shape[1]
        if not r:
            return xp.zeros((a, a, 0)), xp.zeros((a, a, a, a, 0))
        y = self.hamiltonian.op(c).reshape(a, a, d, m)
        one = (q.T @ y).reshape(a, a, r*m)
        right = y.transpose(2, 0, 1, 3).reshape(d, a*a*m)
        if r > a*a*m:
            # Apply E_ij to the smaller set of E_kl C columns. This avoids
            # materializing every E_ji Q when the complement is large.
            t = self.hamiltonian.op(right).reshape(a*a, d, -1)
            left = q.T @ t.transpose(1, 0, 2).reshape(d, -1)
            two = left.reshape(r, a**4, m).transpose(1, 0, 2)
            two = two.reshape(a, a, a, a, r*m)
        else:
            x = self.hamiltonian.op(q).reshape(a, a, d, r)
            left = x.transpose(1, 0, 3, 2).reshape(a*a*r, d)
            two = (left @ right).reshape(a, a, r, a, a, m)
            two = two.transpose(0, 1, 3, 4, 2, 5).reshape(a, a, a, a, r*m)
        for i in range(a):
            two[:, i, i] -= one
        return (one+one.swapaxes(0, 1))*.5, (two+two.transpose(1, 0, 3, 2, 4))*.5


@dataclass
class Reference:
    mol: object
    mo: np.ndarray
    data: dict
    mc: object
    chol: object
    max_mib: int
    mf: object
    aux: object
    solver: object
    df_backend: str


def _lower(l, b):
    return linalg.solve_triangular(l, b.reshape(len(l), -1), lower=True).reshape(b.shape)


def _occupied(dm, closed, overlap=1., xp=np):
    """Embed spin-summed active RDMs with the inactive closed-shell spectators."""
    d, g = dm
    n = closed + len(d)
    active = xp.zeros((n, n))
    active[closed:, closed:] = d
    core = xp.zeros_like(active)
    core[:closed, :closed] = 2*xp.eye(closed)
    one = active + overlap*core
    v = xp.einsum('ij,kl->ijkl', core, one) + xp.einsum('ij,kl->ijkl', active, core)
    two = v - .5*v.transpose(0, 3, 2, 1)
    two[closed:, closed:, closed:, closed:] += g
    return one, two


def _potential(g, one, p, xp=np):
    v = g[:p, :, :, :p]
    return (xp.einsum('ijkl,kl->ij', g[:p, :p], one)
            - .5*xp.einsum('iklj,kl->ij', v, one))


def _inactive(b, dm, p, xp):
    """J[D]-K[D]/2 on the inactive block, without a four-index tensor."""
    q, a = len(b), len(dm)
    bc = b[:, :p, :p]
    ba = b[:, :p, p:p+a]
    charge = 2*xp.trace(bc, axis1=1, axis2=2)
    charge += b[:, p:p+a, p:p+a].reshape(q, -1) @ dm.ravel()
    out = (charge @ bc.reshape(q, -1)).reshape(p, p)
    vc = bc.transpose(1, 0, 2).reshape(p, -1)
    va = ba.transpose(1, 0, 2)
    out -= vc @ vc.T
    out -= .5*((va @ dm).reshape(p, -1) @ va.reshape(p, -1).T)
    return out


def _partial(b, o, db=None):
    """Only (p j | k l), j,k,l occupied or active, is needed in the CP source."""
    q, n, _ = b.shape
    def pair(x, y):
        return x[:, :, :o].reshape(q, n*o).T @ y[:, :o, :o].reshape(q, o*o)
    out = pair(b, b) if db is None else pair(db, b)+pair(b, db)
    return out.reshape(n, o, o, o)


def reference(mol, nact, nelec_active, nstate, *, auxbasis="cc-pvdz-jkfit", nfrozen=0,
              initial_spin=0, seed=None, mo=None, max_mib=2048, backend="cpu"):
    """Optimize a real singlet reference. A seed projects nearby converged orbitals.

    nfrozen is a post-CAS partition of the inactive SA Fock eigenvectors.
    initial_spin selects an RHF/ROHF guess only. All optimized roots are singlets.
    backend selects the post-optimization DF transformation. The optimizer
    here runs on the host. Use native.reference for BAGEL GPU orbitals.
    """
    from pyscf import df, mcscf, scf

    _check(backend in ("cpu", "cuda"), "unknown reference DF backend")

    a, ne, m, k, spin, cap = map(index, (nact, nelec_active, nstate, nfrozen, initial_spin, max_mib))
    p = (mol.nelectron-ne)//2
    n = mol.nao_nr()
    _check(not mol.spin and not mol.symmetry and ne % 2 == 0 and 0 < ne <= 2*a
           and 2*p+ne == mol.nelectron and 0 <= k <= p and p+a <= n and cap > 0,
           "expected a real, symmetry-free singlet with a valid frozen/active partition")
    _check(seed is None or mo is None, "supply either seed or mo")
    _check(not mol.has_ecp() and not mol.pseudo, "all-electron molecular integrals required")
    solver = SingletAverage(a, ne, m, cap)
    mf = scf.RHF(mol).density_fit(auxbasis=auxbasis)
    mc = mcscf.CASSCF(mf, a, ne).density_fit(auxbasis=auxbasis)
    q = df.addons.make_auxmol(mol, mc.with_df.auxbasis).nao_nr()
    _budget(6*q*n*n+3*q*q, cap)
    if seed is not None:
        mo = scf.addons.project_mo_nr2nr(seed.mol, seed.mo, mol)
        gram = mo.T @ mol.intor_symmetric("int1e_ovlp") @ mo
        mo = _lower(linalg.cholesky(gram, lower=True), mo.T).T
    elif mo is None:
        _check(0 <= spin <= mol.nelectron and not spin % 2, "invalid initial spin")
        init = mol.copy()
        init.spin = spin
        guess = (scf.ROHF(init) if spin else scf.RHF(init)).run(conv_tol=1.e-12, chkfile=None)
        _check(guess.converged, "initial HF orbital guess failed")
        mo = guess.mo_coeff
    mo = np.asarray(mo)
    _check(mo.shape == (n, n) and np.isrealobj(mo) and np.isfinite(mo).all() and
           np.linalg.norm(mo.T @ mf.get_ovlp() @ mo-np.eye(n)) < 1.e-7,
           "complete orthonormal real MO basis required")
    mc.fcisolver = solver
    mc.canonicalization = False
    mc.chkfile = None
    mc.conv_tol, mc.conv_tol_grad = 1.e-12, 1.e-9
    mc.ah_lindep, mc.ah_conv_tol = 1.e-29, 1.e-22
    mc.max_cycle_macro = 80
    mc.kernel(mo)
    _check(mc.converged and mc.ncore == p, "SA-CASSCF did not converge")
    data = dict(nclosed=p, nfrozen=k, nact=a, nelec_active=ne,
                e_cas=solver.energies[:m].copy(), ci=mc.ci.copy())
    return _finish(mol, mc.mo_coeff.copy(), data, mf, mc.with_df.auxmol, solver,
                   cap, backend, mc)


def from_orbitals(mol, mo, data, *, auxbasis, max_mib=2048, backend="cpu"):
    """Import already optimized singlet CSFs and full MOs in PySCF AO order.

    The energy and CP steps check the imported subspace and stationarity.
    No SCF iteration, determinant expansion or change of active orbitals.
    """
    from pyscf import df, scf
    _check(backend in ("cpu", "cuda"), "unknown reference DF backend")
    a, ne, p, k = (index(data[x]) for x in ("nact", "nelec_active", "nclosed", "nfrozen"))
    cap = index(max_mib)
    mo, ci, e = (np.asarray(x) for x in (mo, data["ci"], data["e_cas"]))
    n = mol.nao
    _check(not mol.spin and not mol.symmetry and not mol.has_ecp() and not mol.pseudo
           and ne % 2 == 0 and 0 < ne <= 2*a and 2*p+ne == mol.nelectron
           and 0 <= k <= p and p+a <= n and cap > 0, "invalid singlet model")
    _check(ci.ndim == 2 and e.shape == (ci.shape[1],) and np.isrealobj(ci)
           and np.isrealobj(e) and np.isfinite(e).all()
           and np.linalg.norm(ci.T @ ci-np.eye(len(e))) < 1.e-9, "invalid model states")
    _check(mo.shape == (n, n) and np.isrealobj(mo) and
           np.linalg.norm(mo.T @ mol.intor_symmetric("int1e_ovlp") @ mo-np.eye(n)) < 1.e-7,
           "complete orthonormal real MO basis required")
    if backend == "cuda":
        import cupy as xp
    else:
        xp = np
    solver = SingletAverage(a, ne, len(e), cap, xp)
    _check(len(ci) == solver.d, "inconsistent CSF dimension")
    aux = df.addons.make_auxmol(mol, auxbasis)
    mf = scf.RHF(mol).density_fit(auxbasis=auxbasis)
    inputs = dict(nclosed=p, nfrozen=k, nact=a, nelec_active=ne,
                  ci=np.asarray(ci, dtype=np.float64), e_cas=e)
    return _finish(mol, np.asarray(mo, dtype=np.float64), inputs, mf,
                   aux, solver, cap, backend, None)


def _finish(mol, mo, data, mf, aux, solver, cap, backend, mc):
    """Form a full-rank differentiable DF gauge, then fix the inactive gauge."""
    from pyscf import df
    from ..common.df import as_host, workspace_bytes

    p, a, k = (data[x] for x in ("nclosed", "nact", "nfrozen"))
    _check(aux.natm == mol.natm and np.allclose(aux.atom_coords(), mol.atom_coords()),
           "auxiliary centers must match the molecular geometry")
    q, n = aux.nao, mol.nao
    needed = 6*q*n*n+3*q*q
    _budget(needed, cap)
    h = mo.T @ mf.get_hcore() @ mo
    if backend == "cuda":
        import cupy as xp
        import cupyx
        from cupyx.scipy import linalg as device
        from gpu4pyscf.df import int3c2e_bdiv as lib
        if needed*8 > workspace_bytes(xp, cap):
            raise MemoryError("insufficient memory for device DF transformation")
        with cupyx.errstate(linalg="raise"):
            l = xp.linalg.cholesky(lib.int2c2e(aux))
        raw = lib.aux_e2(mol, aux)
        _check(float(xp.max(xp.abs(raw-raw.swapaxes(0, 1)))) <= 1.e-10,
               "non-symmetric or non-finite raw AO factors")
        i, j = xp.tril_indices(n)
        rhs = raw[i, j].T
        del raw
        pairs = device.solve_triangular(l, rhs, lower=True, check_finite=False)
        del rhs
    else:
        xp = np
        l = linalg.cholesky(aux.intor("int2c2e"), lower=True)
        i, j = np.tril_indices(n)
        pairs = _lower(l, df.incore.aux_e2(mol, aux, aosym="s2ij").T)
    # Whiten each unordered AO pair exactly once. With diffuse functions,
    # solving after two separate MO contractions amplifies their roundoff
    # difference by the condition of the auxiliary Cholesky factor.
    ao = xp.empty((q, n, n))
    ao[:, i, j] = pairs
    ao[:, j, i] = pairs
    del pairs
    c = xp.asarray(mo)
    b = c.T @ ao @ c
    del ao
    if 0 < k < p:
        dm = xp.asarray(solver.make_rdm1(solver.xp.asarray(data["ci"])))
        inactive = xp.asarray(h[:p, :p])+_inactive(b, dm, p, xp)
        energies, u = xp.linalg.eigh(inactive)
        _check(float(energies[k]-energies[k-1]) > 1.e-8, "frozen orbital boundary is degenerate")
        # Transform only the affected rows and columns. Retain a host
        # copy of the small rotation for Reference.mo and the h1 checks.
        b[:, :p] = u.T @ b[:, :p]
        b[:, :, :p] = b[:, :, :p] @ u
        rot = as_host(xp, u)
        mo = mo.copy()
        mo[:, :p] = mo[:, :p] @ rot
        h[:p] = rot.T @ h[:p]
        h[:, :p] = h[:, :p] @ rot
    skew = float(xp.max(xp.abs(b-b.swapaxes(1, 2))))
    _check(skew <= 1.e-10, f"non-symmetric or non-finite MO factors ({skew})")
    data = dict(data, h1=h, df=xp.ascontiguousarray(b), enuc=mol.energy_nuc(), df_skew=skew)
    return Reference(mol, mo, data, mc, l, cap, mf, aux, solver, backend)
