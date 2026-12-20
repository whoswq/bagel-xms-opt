"""Small independent checks of the equal-weight three-root Hessian."""
import argparse
from pathlib import Path

import numpy as np
import scipy.linalg as la

from roots import SA3
from curvature import derivatives, embedded_densities, fixed_hessian


def check(path):
    rng = np.random.default_rng(8213)
    solver = SA3(path)
    n, nc, nv = 14, 3, 3
    no = n - nv
    a = slice(nc, no)
    h = 0.015 * rng.standard_normal((n, n))
    h = h + h.T + np.diag(np.arange(n) * 0.15 - 1.5)
    ell = 0.02 * rng.standard_normal((n, n, 25))
    ell += ell.swapaxes(0, 1).copy()
    v = np.einsum('ijQ,klQ->ijkl', ell, ell)
    f = h + 2 * np.einsum('ijpp->ij', v[:, :, :nc, :nc]) - np.einsum('ipjp->ij', v[:, :nc, :, :nc])
    w, z, ham, _ = solver.solve(f[a, a], v[a, a, a, a], full=True)
    roots = z[:, :3]
    d, g = embedded_densities(*solver.densities(roots), n, nc)
    e0 = np.trace((h + f)[:nc, :nc])
    e_rdm = np.einsum('ij,ij', h, d) + 0.5 * np.einsum('ijkl,ijkl', v, g)
    np.testing.assert_allclose(e_rdm, e0 + w[:3].mean(), rtol=0, atol=1.0e-11)
    labels = np.repeat([0, 1, 2], [nc, 8, nv])
    p, r = np.where(labels[:, None] > labels[None, :])
    grad, fixed = fixed_hessian(h, v, d, g, p, r)
    dh, dv = derivatives(f, v, nc, p, r)
    relaxed = fixed - solver.response(dh, dv, w, z)

    # Rotate the whole DF tensor and rediagonalize the singlet Hamiltonian.
    def displaced(angle, k):
        u = la.expm(angle * k)[:, :no]
        hu = u.T @ h @ u
        l = np.einsum('ip,jq,ijr->pqr', u, u, ell, optimize=True)
        rho = np.einsum('iip->p', l[:nc, :nc])
        lc = l[:, :nc].copy().reshape(no, -1)
        fu = hu + 2 * (l @ rho) - lc @ lc.T
        de = np.trace((hu + fu)[:nc, :nc]) - e0
        vu = np.einsum('ijp,klp->ijkl', l[a, a], l[a, a])
        wt, _, ht, _ = solver.solve(fu[a, a], vu)
        return np.array(
            [de + np.trace(roots.T @ (ht - ham) @ roots) / 3, de + (wt[:3] - w[:3]).mean()]
        )

    x = rng.standard_normal(len(p))
    x /= la.norm(x)
    k = np.zeros((n, n))
    k[p, r], k[r, p] = x, -x
    step = 5.0e-4
    plus, minus = displaced(step, k), displaced(-step, k)
    np.testing.assert_allclose(
        (plus + minus) / step**2, [x @ fixed @ x, x @ relaxed @ x], rtol=2.0e-6, atol=1.0e-6
    )
    np.testing.assert_allclose((plus - minus) / (2 * step), x @ grad, rtol=0, atol=1.0e-7)
    k.fill(0.0)
    k[nc, nc + 1], k[nc + 1, nc] = -1.0, 1.0
    gauge = displaced(0.1, k)
    if abs(gauge[1]) > 1.0e-11 or abs(gauge[0]) < 1.0e-9:
        raise AssertionError(gauge)

    # Internal degeneracy must not lead to a pole in the response nor
    # change that response under a rotation of the degenerate pair.
    w[2] = w[1]
    reference = solver.kernel(w, z)
    z[:, 1:3] = z[:, 1:3] @ np.array([[0.8, -0.6], [0.6, 0.8]])
    np.testing.assert_allclose(solver.kernel(w, z), reference, rtol=1.0e-11, atol=1.0e-11)
    print('Three-root RDMs, derivatives, CI response, gauge and degeneracy checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table', type=Path)
    check(parser.parse_args().table)
