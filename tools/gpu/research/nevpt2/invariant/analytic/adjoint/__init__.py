"""Dense real adjoint gradients and physical graph couplings for analytic.pt.

Usage from invariant/:
    from analytic import adjoint, sa_refs
    mc = sa_refs.reference('water')
    data = adjoint.nuclear(mc, order='balanced', eta=1.e-6)
"""
import numpy as np
from scipy.linalg import lu_solve

from analytic import pt, sacasscf
from dyall import check as _check
from response import herm
from .density import pullback, symmetrize


def _orbital(response, h_bar, g_bar):
    """MO rotation cotangent for integrals transformed on all indices."""
    h, g = response.data['h'], response.data['eri']
    n = len(h)
    return 2 * h @ h_bar + 4 * g.reshape(n, -1) @ g_bar.reshape(n, -1).T


def _relax(response, cot):
    """Eliminate orbital and CI tangents by one transposed stationary solve."""
    r = response
    h, g = cot['dh'], cot['deri']
    gamma = cot['gamma'] + _orbital(r, h, g)
    orbital = (gamma - gamma.T)[r.rows, r.cols]
    ci = r.q.T @ cot['dci']
    rhs = np.concatenate((orbital, ci.ravel()))
    z = lu_solve(r.lu, rhs, trans=1) if len(rhs) else rhs
    error = np.linalg.norm(r.matrix.T @ z - rhs)
    _check(error < 1.0e-10 * max(1.0, np.linalg.norm(rhs)), 'inaccurate SA adjoint')
    info = dict(
        variables=len(rhs),
        rhs_norm=float(np.linalg.norm(rhs)),
        z_norm=float(np.linalg.norm(z)),
        residual=float(error),
    )

    # Subtract the orbital and CI multipliers against the explicit perturbation.
    k = np.zeros_like(h)
    k[r.rows, r.cols] = z[: r.no]
    k = k - k.T
    o = r.a + r.p
    one, two = r.dm
    h[:, :o] -= 2 * k[:, :o] @ one
    g[:, :o, :o, :o] -= 2 * np.einsum('pi,ijkl->pjkl', k[:, :o], two, optimize=True)
    if ci.size:
        z_ci = r.q @ z[r.no :].reshape(ci.shape)
        for left, right in zip(z_ci.T, r.c.T):
            t1, t2 = sacasscf._densities(left, right, r.p, r.a, r.occ)
            # In the horizontal gauge <QZ_i|C_i>=0, so closed spectators vanish.
            h[:o, :o] -= (2 / r.m) * t1
            g[:o, :o, :o, :o] -= t2 / r.m
    return herm(h), symmetrize(g), info


def _nuclear(response, h, g, nuc):
    """Contract relaxed densities with AO and auxiliary derivatives once."""
    r, mo = response, response.mo
    grad = nuc * r.nuclear + np.einsum('axpq,pq->ax', r.core, mo @ h @ mo.T)
    # A = MO^T <AO|dAO> MO; integrals contain -A on each MO index.
    a_bar = -_orbital(r, h, g)
    aos = -np.einsum('xpq,pq->px', r.ip_s, mo @ a_bar.T @ mo.T)
    if r.fit is None:
        for _ in range(4):
            g = np.tensordot(g, mo.T, axes=(0, 0))
        aos -= 4 * np.einsum('xpqrs,pqrs->px', r.ip_g, g)
    else:
        fit = r.fit
        # U = J^-1 T^T, ERI = T U. Retain auxiliary motion and the metric.
        n = len(h)
        t_bar = 2 * g.reshape(n * n, n * n) @ fit.u.T
        j_bar = -0.5 * fit.u @ t_bar
        t_ao = mo @ t_bar.T.reshape(-1, n, n) @ mo.T
        aos -= 2 * np.einsum('xpqk,kpq->px', fit.ao, t_ao)
        aux = -np.einsum('xpqk,kpq->kx', fit.aux, t_ao)
        aux -= 2 * np.einsum('xkl,kl->kx', fit.metric, j_bar)
        np.add.at(grad, fit.aux_owner, aux)
    np.add.at(grad, r.owner, aos)
    _check(np.isfinite(grad).all(), 'non-finite nuclear adjoint')
    return grad


class Adjoint:
    """Reuse one SA factorization, QR basis, spectral blocks and transition density."""

    def __init__(self, mc, **options):
        self.response = sacasscf.prepare(mc)
        self.surface = pt.Surface(self.response.data, **options)

    @classmethod
    def from_surface(cls, response, surface):
        """Reuse a prepared SA response and a surface in exactly the same input frame."""
        data = response.data
        if surface.data is not data:
            _check(
                all(k in surface.data and np.array_equal(surface.data[k], v) for k, v in data.items()),
                'incompatible reference and surface data',
            )
        obj = cls.__new__(cls)
        obj.response, obj.surface = response, surface
        return obj

    def weighted(self, weight, *, extra=None):
        """Cartesian contraction with a fixed adiabatic numerator seed.

        Returns an (natom, 3) array and a Z-vector diagnostic record.
        The numerator remains finite inside an isolated degenerate cluster.
        For an additive model correction see pullback's extra callback.
        """
        cot = pullback(self.surface, weight, extra=extra)
        h, g, info = _relax(self.response, cot)
        return _nuclear(self.response, h, g, cot['denuc']), info

    def all(self, min_gap=1.0e-7, *, extra=None):
        """Each unique element takes one Z-vector independent of the atom count."""
        _check(0 <= min_gap < np.inf, 'invalid energy gap threshold')
        n, e = self.response.mol.natm, self.surface.energies
        m = len(e)
        info = dict(**self.response.info, solves=[])
        num = np.empty((m, m, n, 3))
        for i in range(m):
            for j in range(i, m):
                seed = np.zeros((m, m))
                seed[i, j] = 1.0
                value, stats = self.weighted(seed, extra=extra)
                info['solves'].append(dict(i=i, j=j, **stats))
                num[i, j] = num[j, i] = value
        gap = e[None, :] - e[:, None]
        regular = np.abs(gap) > min_gap
        nac = np.divide(
            num, gap[:, :, None, None], out=np.full_like(num, np.nan), where=regular[:, :, None, None]
        )
        ii = np.arange(m)
        nac[ii, ii] = 0.0
        grad = num[ii, ii].copy()
        grad[np.any(~regular & ~np.eye(m, dtype=bool), axis=1)] = np.nan
        return dict(energies=e.copy(), gradients=grad, numerator=num, nac=nac, info=info)


def nuclear(mc, *, min_gap=1.0e-7, **options):
    """All Cartesian gradients, numerators and NACs in the analytic.pt conventions."""
    return Adjoint(mc, **options).all(min_gap)
