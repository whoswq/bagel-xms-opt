"""Equal-weight singlet SA3-CAS(8,8) and five-state endpoint diagnostics."""
from pathlib import Path
import math
import sys

import numpy as np
import scipy.linalg as la

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'stability'))
from singlet import Singlet


class SA3(Singlet):
    targets = 3

    def solve(self, h, v, full=False):
        ham = self.hamiltonian(h, v)
        w, z = la.eigh(
            ham, driver='evd' if full else 'evr', subset_by_index=None if full else (0, 4)
        )
        residual = la.norm(ham @ z[:, :5] - z[:, :5] * w[:5], axis=0)
        if not np.isfinite(w).all() or np.max(residual) > 1.0e-11:
            raise ValueError('Inaccurate singlet solution')
        # The state average is smooth under internal degeneracy. A closing
        # boundary gap to the first excluded state requires special treatment.
        if w[3] - w[2] <= 1.0e-8:
            raise ValueError('Insufficient SA3 boundary gap')
        return w, z, ham, residual

    def kernel(self, w, z):
        """Negative of the CI-relaxation contribution in coefficient space."""
        if z.shape != (self.n, self.n):
            raise ValueError('The complete singlet spectrum is required')
        response = 0.0
        for i in range(3):
            actions = np.stack([op @ z[:, i] for op in self.ops])
            t = (actions @ z[:, 3:]) / np.sqrt(w[3:] - w[i])
            response += (2.0 / 3.0) * (t @ t.T)
        return response

    def response(self, dh, dv, w, z):
        coeff = self.coefficients(dh, dv)
        return (coeff @ self.kernel(w, z)) @ coeff.T

    def densities(self, roots):
        if roots.shape != (self.n, 3):
            raise ValueError('Expected the three averaged singlet roots')
        # The inherited bilinear RDM map includes a factor of 1/2.
        return super().densities(roots * np.sqrt(2.0 / 3.0))


def record(solver, w, z, core, residual, ci):
    nr = ci.shape[1]
    if nr not in (2, 3):
        raise ValueError('Expected SA2 or SA3')
    inner = z[:, :5].T @ (solver.p @ ci)
    sv = la.svdvals(inner[:nr])
    if min(sv) < 0.99999:
        raise ValueError(f'Saved root span fails to reproduce the reference {sv}')
    report = dict(
        energies=(core + w[:5]).tolist(),
        gaps=np.diff(w[:5]).tolist(),
        CI_residual=residual.tolist(),
        archived_CI_abs=np.abs(inner).tolist(),
        archived_CI_singular=sv.tolist(),
    )
    strings = math.comb(solver.m, solver.pairs)
    determinants = (solver.p.T @ z[:, :5]).T.reshape(5, strings, strings)
    return report, determinants


def projected(solver, archive):
    """Re-solve five roots at an SA2 endpoint with all frozen terms included."""
    nc = int(archive['nc'])
    a = slice(nc, nc + 8)
    l, h = archive['L'], archive['h']
    rho = np.einsum('iip->p', l[:nc, :nc])
    k = l[:, :nc].copy().reshape(len(h), -1)
    f = h + 2 * (l @ rho) - k @ k.T
    core = float(archive['frozen']) + np.trace((h + f)[:nc, :nc])
    aa = l[a, a].copy().reshape(64, -1)
    v = (aa @ aa.T).reshape(8, 8, 8, 8)
    w, z, _, res = solver.solve(f[a, a], v)
    report, det = record(solver, w, z, core, res, archive['ci'])
    report['delta'] = (core + w[:2] - archive['original']).tolist()
    report['L_sha256'] = str(archive['L_sha256'])
    if str(archive['csf_sha256']) != solver.sha256:
        raise ValueError('Wrong singlet table')
    return archive['coeff'][:, :92], det, report
