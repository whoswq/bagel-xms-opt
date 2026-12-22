"""Shared restricted singlet CAS and many-electron overlap helpers for C6H6."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from pyscf import fci, gto, mcscf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dyall

CORE, ACTIVE, NELEC = 18, 6, (3, 3)
ORBITALS = fci.cistring.gen_occslst(range(6), 3)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@lru_cache(maxsize=1)
def singlets():
    """An orthonormal basis of all 175 singlets in the Ms = 0 CAS(6,6)."""
    s2 = np.column_stack([fci.spin_op.contract_ss(c, ACTIVE, NELEC).ravel() for c in np.eye(400)])
    values, vec = np.linalg.eigh(s2)
    require(np.count_nonzero(abs(values) < 1.e-10) == 175, 'singlet count')
    return vec[:, :175]


def spectrum(h, g, ecore):
    addr, matrix = fci.direct_spin1.pspace(h, g, ACTIVE, NELEC, np=400)
    require(np.array_equal(addr, np.arange(400)), 'incomplete CI matrix')
    w = singlets()
    e, u = np.linalg.eigh(w.T @ matrix @ w)
    return e + ecore, w @ u


class SingletCI(fci.direct_spin0.FCISolver):
    """Resolve entire multiplets even if the Davidson guesses miss one component."""
    def kernel(self, h1, h2, norb, nelec, ci0=None, nroots=1, ecore=0., **kwargs):
        require(norb == ACTIVE and tuple(nelec) == NELEC, 'unexpected active space')
        e, c = spectrum(h1, h2, ecore)
        self.converged = [True]*nroots
        return e[:nroots], [v.reshape(20, 20).copy() for v in c[:, :nroots].T]


def optimize(mf, guess, roots):
    mc = mcscf.CASSCF(mf, ACTIVE, NELEC)
    mc.fcisolver = SingletCI(mf.mol)
    mc.state_average_([1./roots]*roots)
    mc.conv_tol, mc.conv_tol_grad = 1.e-11, 3.e-7
    mc.ah_lindep, mc.ah_conv_tol = 1.e-22, 1.e-13
    mc.max_cycle_macro = 50
    mc.kernel(guess)
    require(mc.converged and mc.ncore == CORE, 'SA-CASSCF did not converge')
    return mc


@dataclass
class Pair:
    """The two roots in the model space, excluding first-order external amplitudes."""
    mol: object
    mo: np.ndarray
    ci: np.ndarray
    e: np.ndarray


def many_body(left, right, overlap):
    """Factor out the common closed shell and retain core-active cross overlaps."""
    s = left.mo[:, :24].T @ overlap @ right.mo[:, :24]
    cc = s[:CORE, :CORE]
    reduced = s[CORE:, CORE:] - s[CORE:, :CORE] @ np.linalg.solve(cc, s[:CORE, CORE:])
    t = np.linalg.det(reduced[ORBITALS[:, None, :, None], ORBITALS[None, :, None, :]])
    one_spin = np.linalg.det(cc)*t
    b = right.ci.T.reshape(-1, 20, 20)
    transformed = one_spin @ b @ one_spin.T
    return left.ci.T @ transformed.reshape(len(b), -1).T


def overlap(a, b):
    return many_body(a, b, gto.intor_cross('int1e_ovlp', a.mol, b.mol))


def gap_vector(center, pair):
    u, sv, vt = np.linalg.svd(overlap(center, pair))
    align = u @ vt
    h = (align * (pair.e - pair.e.mean())) @ align.T
    return np.array([h[0, 0]-h[1, 1], 2*h[0, 1]]), float(min(sv))


def loop(center, pairs, radius):
    """Polar transport for winding and slopes. Use raw links for the Berry signs."""
    require(len(pairs) % 4 == 0, 'axis points missing')
    links, vectors, singular, gaps = [], [], [], []
    for i, pair in enumerate(pairs):
        links.append(np.diag(overlap(pairs[i-1], pair)))
        v, sv = gap_vector(center, pair)
        vectors.append(v)
        singular.append(sv)
        gaps.append(float(pair.e[1]-pair.e[0]))
    links, vectors = np.asarray(links), np.asarray(vectors)
    z = vectors[:, 0] + 1j*vectors[:, 1]
    winding = np.angle(np.roll(z, -1)/z).sum()/(2*np.pi)
    out = dict(berry_signs=np.sign(links).prod(axis=0).astype(int).tolist(),
               abs_winding=float(abs(winding)), min_abs_link=float(abs(links).min()),
               min_center_singular=min(singular), gap_Eh=gaps)
    if radius is not None:
        k = len(pairs)//4
        jac = (vectors[[0, k]] - vectors[[2*k, 3*k]]).T/(2*radius)
        s = np.linalg.svd(jac, compute_uv=False)
        out.update(slopes_Eh_per_bohr=s.tolist(), rank_at_1e_4=int(sum(s > 1.e-4)))
    return out


def validate(out, enclosing):
    require(min(out['gap_Eh']) > 1.e-7 and out['min_abs_link'] > .8 and
            out['min_center_singular'] > .8, 'unresolved or discontinuous loop')
    require(out['berry_signs'] == ([-1, -1] if enclosing else [1, 1]) and
            abs(out['abs_winding']-int(enclosing)) < 1.e-8, 'wrong topology')
    if enclosing:
        require(out['rank_at_1e_4'] == 2, 'rank-deficient branching plane')
