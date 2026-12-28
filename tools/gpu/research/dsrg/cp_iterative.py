# SPDX-License-Identifier: GPL-3.0-or-later
"""Projected CSF response without a dense active Hamiltonian or null basis."""
from copy import copy

import numpy as np

from ..common.panels import PanelProducts
from .density import _kernel


def _diagonal(op, h, g):
    """Diagonal of h E + g (EE - delta E)/2 from ordered CSF rows.

    For p != q only E_pq E_qp returns to the original occupation.
    Its diagonal is the squared row norm of E_pq. Both remaining
    diagonal generators are number operators in the Shavitt basis.
    """
    xp, a, d = op.xp, op.a, op.d
    if xp is np:
        norm = np.asarray(op.op.matrix.power(2).sum(axis=1)).ravel()
    else:
        ptr, _, v = op.op.csr
        prefix = xp.empty(v.size+1)
        prefix[0] = 0.
        xp.cumsum(v*v, out=prefix[1:])
        norm = xp.diff(prefix[ptr])
    norm = norm.reshape(a, a, d)
    occ = xp.rint(xp.sqrt(xp.maximum(0., xp.einsum('iik->ik', norm))))
    eps = xp.diag(h-.5*xp.einsum("pqqs->ps", g))
    coul = xp.einsum('iijj->ij', g)
    exch = xp.einsum('ijji->ij', g)*(1-xp.eye(a))
    return eps @ occ + .5*xp.sum(occ*(coul @ occ), axis=0) + .5*(exch.ravel() @ norm.reshape(-1, d))


def _project(c, x):
    return x-c @ (c.T @ x)


class Mixed:
    """B = d(orbital gradient)/dC in the original CSFs.

    The (nonactive,active) rows need the transition two-body density.
    Contract one root into these rows immediately. Closed columns of
    the generalized Fock instead factor through just a^2 density rows.
    """
    def __init__(self, cp, op, h, g):
        xp, p, o, sl = cp.xp, cp.p, cp.o, cp.a
        d, m = cp.c.shape
        a, n = o-p, len(h)
        self.xp, self.n, self.d, self.m = xp, cp.no, d, m
        self.scale = 4./m
        self.mm = PanelProducts(xp, scratch=min(cp.info['budget_bytes']//32, 32 << 20))
        self.first = p*a
        self.active = xp.nonzero((cp.rows < o) | (cp.cols >= p))[0]
        self.closed = xp.nonzero(cp.cols < p)[0]
        if p:
            r, i = cp.rows[self.closed], cp.cols[self.closed]
            self.j = (2*g[r, i, sl, sl]-g[:, sl, sl, :p].transpose(0, 3, 1, 2)[r, i])
            self.j = self.j.reshape(len(r), a*a)
        self.t1 = xp.empty((a*a, d*m))
        self.f = xp.empty((len(self.active), d*m))
        cols = xp.concatenate((xp.arange(p), xp.arange(o, n)))
        field = cp._closed_field(h, g)[cols]
        eri = g[cols, sl, sl, sl]
        self.images = y = op.op(cp.c).reshape(a, a, d, m)
        # Sum l,m with the symmetric pair before the second generator.
        # f[t,i] = h[t,k] E_ki (sym) + (E_ik+E_ki) M_k(t)/2
        #          - ((t k|k m) E_im + (t k|l i) E_kl)/2.
        # Keep the two ordered contact terms until after contraction.
        half = .5*xp.einsum('tkkm->tm', eri)
        first_field = field*.5
        second_field = field*.5-half
        second_contact = eri.transpose(0, 3, 1, 2).reshape((n-a)*a, a*a)
        pair = eri.transpose(1, 2, 3, 0).reshape(a, a*a, n-a)
        for j in range(m):
            one = y[..., j]
            self.t1[:, j::m] = .5*(one+one.swapaxes(0, 1)).reshape(a*a, d)
            vectors = one.reshape(a*a, d)
            f = first_field @ vectors.reshape(a, -1)
            f += second_field @ one.swapaxes(0, 1).reshape(a, -1)
            f -= .5*(second_contact @ vectors).reshape(n-a, a*d)
            f = f.reshape(n-a, a, d)
            # Process the nonactive index in panels to bound the temporary
            # M_k. Neither M nor EE C is retained for other roots.
            for start in range(0, n-a, cp.work.image_width):
                end = min(n-a, start+cp.work.image_width)
                w = end-start
                z = xp.ascontiguousarray(vectors.T @ pair[..., start:end])
                part = xp.empty_like(z)
                if xp is np:
                    mat = op.op.matrix
                    for i in range(a):
                        part[i].fill(0.)
                        for k in range(a):
                            for l in (i*a+k, k*a+i):
                                part[i] += mat[l*d:(l+1)*d] @ z[k]
                else:
                    _kernel("dsrg_symmetric_images")(
                        ((part.size+255)//256,), (256,), (*op.op.csr, z, part, np.int32(a),
                                                          np.int32(d), np.int32(w)))
                f[start:end] += .5*part.transpose(2, 0, 1)
                del z, part
            self.f[:self.first, j::m] = -f[:p].swapaxes(0, 1).reshape(self.first, d)
            self.f[self.first:, j::m] = f[p:].reshape((n-o)*a, d)
            del f

    def restrict(self, q):
        """Materialize B in a small explicit complement after contraction.

        Project only active-row coefficients and one-RDMs. The two-RDM
        is still recovered from the converged Z vectors.
        """
        def project(z):
            t = z.reshape(len(z), self.d, self.m).transpose(1, 0, 2)
            out = (q.T @ t.reshape(self.d, -1)).reshape(q.shape[1], len(z), self.m)
            return out.transpose(1, 0, 2).reshape(len(z), -1)
        one = project(self.t1)
        b = self.xp.zeros((self.n, one.shape[1]))
        b[self.active] = project(self.f)
        if self.first:
            b[self.closed] += self.j @ one
        # Only images are used by two() after restriction.
        del self.f, self.t1
        return one, self.scale*b

    def forward(self, x):
        z = self.xp.zeros((self.n, x.shape[1]))
        z[self.active] = self.mm(self.f, x)
        if self.first:
            z[self.closed] += self.mm(self.j, self.mm(self.t1, x))
        return self.scale*z

    def reverse(self, x):
        y = self.mm(self.f.T, x[self.active])
        if self.first:
            y += self.mm(self.t1.T, self.mm(self.j.T, x[self.closed]))
        return self.scale*y

    def two(self, op, v):
        """Only the converged Z vectors require a relaxed two-RDM."""
        xp, a = self.xp, op.a
        # Subtract the ordered contact before symmetrizing. Replacing
        # <Z|E_il|C> by its symmetric part changes the ordered two-RDM.
        y = self.images.reshape(a*a, -1)
        one = (v @ y.T).reshape(-1, a, a)
        out = xp.empty((len(v),)+(a,)*4)
        for row, x in enumerate(v):
            z = op.op(x.reshape(self.d, self.m)).reshape(a, a, -1)
            t = (z.swapaxes(0, 1).reshape(a*a, -1) @ y.T).reshape((a,)*4)
            for i in range(a):
                t[:, i, i] -= one[row]
            out[row] = .5*(t+t.transpose(1, 0, 3, 2))
        return out


class Projected:
    """Batched orbital and projected CSF response, with C.T X=0.

    Solve the coupled system with PCG and retry failed columns with MINRES
    before attempting elimination of the orbital block A. The latter uses
    K X = P [D X - B.T A^{-1} B X], D X = (2/m)(H X-X e).
    Response checks the original equations after back transformation.
    """
    def __init__(self, cp, oo, h, g, model):
        self.xp, self.c, self.n, self.e = cp.xp, cp.c, len(oo), model
        xp, c, n = self.xp, self.c, self.n
        self.d, self.m = c.shape
        self.info = cp.info
        self.a = oo
        self.op = copy(cp.solver.hamiltonian)
        active, eri = cp._closed_field(h, g)[cp.a], g[cp.a, cp.a, cp.a, cp.a]
        self.op.bind(active, eri)
        self.mixed = Mixed(cp, self.op, h, g)
        self.u = None
        self.diag_o = 1./xp.maximum(xp.abs(xp.diag(oo)), 1.e-4)[:, None]
        diag = _diagonal(self.op, active, eri)[:, None] - xp.diag(model)
        self.inv = (.5*self.m/xp.maximum(xp.abs(diag), 1.e-4)).reshape(-1, 1)
        self.info.update(factorization='projected_csf', factor_order=0, orbital_gap=None,
                         krylov_steps=0, max_krylov_steps=0, minres_steps=0, minres_rhs=0,
                         ci_hamiltonian_bytes=0,
                         mixed_bytes=self.mixed.f.nbytes+self.mixed.t1.nbytes)

    def project(self, x):
        return _project(self.c, x.reshape(self.d, -1)).reshape(x.shape)

    def _d(self, x, transpose=False):
        y = self.op(x.reshape(self.d, -1))
        e = self.e if transpose else self.e.T
        z = e @ x.reshape(self.d, self.m, -1)
        return (2./self.m)*(y.reshape(x.shape)-z.reshape(x.shape))

    def _orbital(self, y):
        mm = self.mixed.mm
        return mm(self.u, mm(self.u.T, y)/self.w[:, None])

    def action(self, x, transpose=False):
        a = self.a.T if transpose else self.a
        u, v = x[:self.n], x[self.n:]
        return self.xp.concatenate((self.mixed.mm(a, u) + self.mixed.forward(v),
                                    self.project(self._d(v, transpose)+self.mixed.reverse(u))))

    def _schur(self, x, transpose):
        y = self._orbital(self.mixed.forward(x))
        return self.project(self._d(x, transpose)-self.mixed.reverse(y))

    def _precondition(self, r, joint):
        if not joint:
            return self.project(self.inv*r)
        return self.xp.concatenate((self.diag_o*r[:self.n],
                                    self.project(self.inv*r[self.n:])))

    def _minres(self, y, transpose):
        """Paige-Saunders recurrence for the projected symmetric system.

        T = P S with S the positive square root of the diagonal inverse
        preconditioner. Solve (T.T H T) z = T.T y, return T z. The caller
        projects y and action already projects its output. In particular,
        a singular orbital block is allowed. Only two Lanczos directions
        and two solution directions persist, independent of iteration count.
        """
        xp = self.xp
        s = xp.sqrt(xp.concatenate((self.diag_o, self.inv)))
        self.info['minres_rhs'] += y.shape[1]
        # ||S r|| >= min(S) ||r|| on the physical subspace.
        tol = s.min()*2.e-12*xp.maximum(1., xp.linalg.norm(y, axis=0))
        v = s*y
        phi = xp.linalg.norm(v, axis=0)
        live = phi > tol
        failed = xp.zeros_like(live)
        v /= xp.where(live, phi, 1.)
        x = xp.zeros_like(y)
        prev = w = old_w = xp.zeros_like(y)
        beta = dbar = eps = sn = 0.
        cs = -1.
        for it in range(1, 401):
            p = s*v
            p[self.n:] = self.project(p[self.n:])
            q = self.action(p, transpose)
            del p
            q *= s
            q -= beta*prev
            alpha = xp.sum(q*v, axis=0)
            q -= alpha*v
            beta = xp.linalg.norm(q, axis=0)
            # Apply the preceding plane rotation, then eliminate beta.
            delta = cs*dbar + sn*alpha
            gbar = sn*dbar - cs*alpha
            old_eps, eps, dbar = eps, sn*beta, -cs*beta
            gamma = xp.hypot(gbar, beta)
            valid = live & (gamma > 0.) & (gamma < np.inf)
            failed |= live & ~valid
            divisor = xp.where(valid, gamma, 1.)
            cs, sn = xp.where(valid, gbar/divisor, 0.), xp.where(valid, beta/divisor, 0.)
            step = xp.where(valid, phi*cs, 0.)
            phi = xp.where(valid, phi*sn, phi)
            old_w, w = w, (v - old_eps*old_w - delta*w)/divisor
            x += w*step
            live = valid & (phi > tol)
            if it % 4 == 0 and not bool(live.any()):
                break
            beta = xp.where(live, beta, 0.)
            q *= xp.where(live, 1./xp.where(live, beta, 1.), 0.)
            prev, v = v, q
        self.info['minres_steps'] += it
        self.info['krylov_steps'] += it
        self.info['max_krylov_steps'] = max(self.info['max_krylov_steps'], it)
        if bool((live | failed).any()) or not bool(xp.isfinite(x).all()):
            return None
        x *= s
        x[self.n:] = self.project(x[self.n:])
        return x

    def _iterate(self, y, transpose, joint):
        xp, b = self.xp, self.mixed
        u, v = y[:self.n], y[self.n:]
        r = y.copy() if joint else self.project(v - b.reverse(self._orbital(u)))
        x = xp.zeros_like(r)
        p = self._precondition(r, joint)
        rho = xp.sum(p*r, axis=0)
        threshold = 2.e-12*xp.maximum(1., xp.linalg.norm(y, axis=0))
        live = xp.linalg.norm(r, axis=0) > threshold
        failed = xp.zeros_like(live)
        for it in range(1, 401):
            w = self.action(p, transpose) if joint else self._schur(p, transpose)
            denom = xp.sum(p*w, axis=0)
            # The SA Hessian can be indefinite even for well separated
            # CAS roots. Guard the division on device, independently per RHS.
            failed |= live & ~((denom > 1.e-14*rho) & (denom < np.inf))
            live &= ~failed
            alpha = xp.where(live, rho/xp.where(live, denom, 1.), 0.)
            x += p*alpha
            r -= w*alpha
            done = ~live
            live = live & (xp.linalg.norm(r, axis=0) > threshold)
            if it % 4 == 0 and not bool(live.any()):
                break
            z = self._precondition(r, joint)
            next_rho = xp.sum(r*z, axis=0)
            beta = xp.where(live, next_rho/xp.where(done, 1., rho), 0.)
            p = z+p*beta
            rho = next_rho
        self.info['krylov_steps'] += it
        self.info['max_krylov_steps'] = max(self.info['max_krylov_steps'], it)
        failed |= live | ~xp.isfinite(x).all(axis=0)
        if joint:
            x[self.n:] = self.project(x[self.n:])
            return x, failed
        x = self.project(x)
        return xp.concatenate((self._orbital(u-b.forward(x)), x)), failed

    def eliminate(self):
        xp = self.xp
        w, u = xp.linalg.eigh((self.a+self.a.T)*.5)
        low = float(xp.abs(w).min())
        if not low > 1.e-10*max(1., float(xp.abs(w).max())):
            return False
        self.w, self.u = w, u
        self.info.update(orbital_gap=low, factor_order=self.n)
        return True

    def solve(self, y, transpose=False):
        # For many RHS an orbital factorization can amortize its cubic
        # cost in a few dozen B and B.T products. Keep the joint method
        # when the spectrum of A is unsuitable or its cost dominates.
        mixed = self.info.get('mixed_bytes', 0)//8
        if (self.u is None and self.n**3 <= 16*mixed*y.shape[1] and
                not self.info.get('orbital_factor_attempted')):
            self.info['orbital_factor_attempted'] = True
            self.eliminate()
        x, failed = self._iterate(y, transpose, self.u is None)
        if bool(failed.any()):
            rhs = y[:, failed]
            retry = self._minres(rhs, transpose)
            if retry is None:
                if self.u is not None:
                    raise ValueError("projected CP iteration failed")
                if not self.eliminate():
                    raise ValueError("singular orbital block for projected CP response")
                retry, failed_again = self._iterate(rhs, transpose, False)
                if bool(failed_again.any()):
                    raise ValueError("projected CP iteration failed")
            x[:, failed] = retry
        return x
