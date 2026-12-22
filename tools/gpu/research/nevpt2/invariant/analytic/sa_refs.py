"""Independent tightly stationary PySCF references used for derivative checks."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.lib.parameters import BOHR
from pyscf.mcscf import newton_casscf
from scipy import linalg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethylene import twist
from topology import h3


@lru_cache(maxsize=8)
def _singlets(n, electrons):
    d = fci.cistring.num_strings(n, electrons[0])**2
    ss = np.column_stack([fci.spin_op.contract_ss(v, n, electrons).ravel() for v in np.eye(d)])
    eig, u = np.linalg.eigh(ss)
    return u[:, abs(eig) < 1.e-9]


class _ExactSinglet(fci.direct_spin0.FCISolver):
    """Avoid approximate Davidson eigenvectors as a source of displaced-point noise."""
    def kernel(self, h1, eri, norb, nelec, ci0=None, ecore=0, **kwargs):
        x = _singlets(norb, tuple(nelec))
        n = fci.cistring.num_strings(norb, nelec[0])
        addr, h = fci.direct_spin1.pspace(h1, eri, norb, nelec, np=n*n)
        if not np.array_equal(addr, np.arange(n*n)):
            raise ValueError('unexpected determinant order')
        e, v = np.linalg.eigh(x.T @ h @ x)
        self.converged = [True]*self.nroots
        return e[:self.nroots]+ecore, [(x@j).reshape(n, n) for j in v.T[:self.nroots]]


def refine(mc):
    """Use PySCF's independent Newton operator for the final stationarity iterations."""
    if not mc.converged:
        raise ValueError('starting CASSCF did not converge')
    for _ in range(5):
        eris = mc.ao2mo(mc.mo_coeff)
        mc.e_tot, mc.e_cas, mc.ci = mc.casci(mc.mo_coeff, None, eris)
        grad, _, hop, _ = newton_casscf.gen_g_hop(mc, mc.mo_coeff, mc.ci, eris)
        if np.linalg.norm(grad) < 1.e-12:
            return mc
        m = len(mc.ci)
        ci = np.asarray(mc.ci).reshape(m, -1)
        no = len(grad)-ci.size
        # Remove every in-model CI direction from PySCF's Newton equation.
        p = linalg.block_diag(np.eye(no), np.kron(np.eye(m), np.eye(ci.shape[1])-ci.T @ ci))
        jac = np.column_stack([hop(v) for v in np.eye(len(grad))])
        dx = linalg.solve(p @ jac @ p + np.eye(len(grad))-p, -p @ grad)
        mc.mo_coeff = mc.mo_coeff @ linalg.expm(mc.unpack_uniq_var(dx[:no]))
    raise ValueError('Newton refinement did not converge')


def reference(case, delta=None):
    """Converge a fresh wavefunction with an optional displacement in bohr."""
    dr = 0. if delta is None else np.asarray(delta)
    if case == 'ethylene':
        return refine(twist.casscf(twist.geometry([-.018, -.15])+BOHR*dr))
    if case == 'h3':
        coords = np.array([[2., 0., 0.], [-1., np.sqrt(3.), 0.],
                           [-1., -np.sqrt(3.), 0.]])/np.sqrt(3)
        opts = dict(atom=list(zip('HHH', coords+dr)), unit='Bohr', basis='6-31g', verbose=0)
        guess = scf.RHF(gto.M(charge=1, **opts)).run(conv_tol=1.e-13)
        mol = gto.M(spin=1, **opts)
        mc = mcscf.CASSCF(scf.ROHF(mol), 3, (2, 1))
        mc.fcisolver = h3.TwoRoots(mol)
    else:
        if case == 'lih':
            atoms, n = ['Li', 'H'], 2
            coords = np.array([[0., 0., 0.], [0., 0., 3.1]])
        elif case == 'water':
            atoms, n = ['O', 'H', 'H'], 4
            coords = np.array([[0., 0., 0.], [1.42, 0., 1.08], [-1.38, 0., 1.17]])
        else:
            raise ValueError(case)
        mol = gto.M(atom=list(zip(atoms, coords+dr)), unit='Bohr', basis='6-31g', verbose=0)
        guess = scf.RHF(mol).run(conv_tol=1.e-12)
        mc = mcscf.CASSCF(guess, n, n)
        mc.fcisolver = _ExactSinglet(mol)
    if not guess.converged:
        raise ValueError('orbital guess did not converge')
    mc.state_average_([.5, .5])
    mc.conv_tol = 1.e-11
    mc.conv_tol_grad = 1.e-6
    mc.max_cycle_macro = 100
    mc.kernel(guess.mo_coeff)
    return refine(mc)
