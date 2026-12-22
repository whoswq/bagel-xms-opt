"""Regularized spin-scalar Dyall model with a third-order physical interaction."""
from copy import copy
from time import perf_counter

import numpy as np

from analytic import adjoint, pt, sacasscf
from dyall import check as _check
from response import divided, herm, kernel
from .interaction import Interaction, integrals, rotate


def _generator(surface):
    """Reuse the full-parameter projection for the half-parameter unitary generator."""
    ref = copy(surface)
    ref.s = surface.s / 2

    def retune(sp):
        y = copy(sp)
        y.s = ref.s
        y.f = kernel(y.x, ref.s)
        y.raw = y.f * y.b
        y.t = -(y.v @ y.raw)
        y.rational = bool(np.min(ref.s * y.x**2) >= 52.0)
        if not y.rational:
            y.model = divided(y.x[:, :, :, None], y.x[:, :, None, :], ref.s)
        return y

    ref.classes = []
    for src in surface.classes:
        cls = copy(src)
        if ref.order:
            cls.spec = retune(src.spec)
            cls.t = cls.unstack(cls.y @ cls.matrix(cls.spec.t))
        else:
            cls.blocks = [copy(b) for b in src.blocks]
            for b in cls.blocks:
                b.spec = retune(b.spec)
            cls.t = [b.spec.t for b in cls.blocks]
        ref.classes.append(cls)
    ref.pairs = []
    for src in surface.pairs:
        pair = copy(src)
        pair.f = kernel(pair.off, ref.s)
        pair.x = -pair.f * pair.v
        ref.pairs.append(pair)
    # This secondary object is used only for X and its pullback at zero energy seed.
    ref.masks, ref.x = ref.wave()
    _check(np.array_equal(ref.masks, surface.masks), 'generator order mismatch')
    return ref


class Cubic:
    """A fresh analytic.pt surface plus X^T V X, with the original PT2 physical graph.

    Use nuclear() for derivatives. The second-order graph determines the connection,
    while the corrected energy matrix determines the adiabatic mixing.
    """

    def __init__(
        self,
        data,
        *,
        order='balanced',
        s=100.0,
        eta=1.0e-6,
        max_dim=500,
        max_mib=1024,
        device='cpu',
        plan=None,
        sparse_library=None
    ):
        t0 = perf_counter()
        ref = pt.Surface(data, order=order, s=s, eta=eta, max_dim=max_dim, max_mib=max_mib)
        t1 = perf_counter()
        self._install(ref, device, plan, max_mib, sparse_library)
        self.timings.update(second_s=t1 - t0, total_s=perf_counter() - t0)

    def _install(self, ref, device, plan, max_mib, sparse_library):
        t0 = perf_counter()
        self._ref = ref
        self.second = ref.u @ ref.heff @ ref.u.T
        self._half = _generator(ref)
        self.x = self._half.x[len(ref.c) :]
        v = integrals(ref)
        t1 = perf_counter()
        if plan is None:
            plan = Interaction(ref, device, max_mib, sparse_library)
        else:
            _check(sparse_library is None, 'supply a plan or a library, not both')
            plan.check(ref)
            _check(device == plan.device, 'plan and device mismatch')
        self.plan = plan
        t2 = perf_counter()
        self.image = plan.apply(self.x, v)
        self.timings = dict(lift_s=t1 - t0, indexing_s=t2 - t1, action_s=perf_counter() - t2)
        raw = self.x.T @ self.image
        _check(
            np.isfinite(raw).all() and np.linalg.norm(raw - raw.T) < 1.0e-12 * max(1.0, np.linalg.norm(raw)),
            'nonfinite or asymmetric third-order matrix',
        )
        k3 = herm(raw)
        self.third = ref.u @ k3 @ ref.u.T
        ref.heff = ref.heff + k3
        self.heff = self.second + self.third
        self.energies, ref.v = np.linalg.eigh(ref.heff)
        ref.energies = self.energies
        ref.states = ref.x @ ref.norm @ ref.v
        ref.rho = None
        self.rot, self.states, self.masks = ref.rot, ref.states, ref.masks
        self.residual = ref.residual

    def _extra(self, ref, w):
        """Reverse the physical V and the generator, including the auxiliary projection."""
        xbar = np.zeros_like(ref.x)
        xbar[len(ref.c) :] = 2 * self.image @ w
        b, h, g = self.plan.densities(self.x, w)
        p, o, sl, r = ref.p, ref.o, ref.sl, ref.rot
        f = np.zeros_like(h)
        f[:p, :p] = -h[:p, :p] + 2 * b * np.eye(p)
        f[o:, o:] = -h[o:, o:]
        fc = np.zeros_like(h)
        fc[sl, sl] = -h[sl, sl]
        fc[:p, :p] -= b * np.eye(p)
        h[:p, :p] -= b * np.eye(p)
        g[(sl,) * 4] = 0.0
        values = dict(x=xbar, f=f, fc=fc, dh=r @ h @ r.T, deri=rotate(g, r.T))
        return adjoint.pullback(self._half, np.zeros_like(w), extra=lambda *_: values)

    def pullback(self, weight):
        """MO, reference and connection cotangents of an adiabatic numerator."""
        return adjoint.pullback(self._ref, weight, extra=self._extra)

    def response(self, reference, min_gap=1.0e-7):
        """Analytic gradients and coupling vectors using a matching stationary reference."""
        obj = adjoint.Adjoint.from_surface(reference, self._ref)
        return obj.all(min_gap=min_gap, extra=self._extra)


def nuclear(
    mc,
    *,
    order='balanced',
    s=100.0,
    eta=1.0e-6,
    max_dim=500,
    max_mib=1024,
    min_gap=1.0e-7,
    sparse_library=None
):
    """One transposed SA solve per unique numerator, including both kernel parameters."""
    reference = sacasscf.prepare(mc)
    model = Cubic(
        reference.data,
        order=order,
        s=s,
        eta=eta,
        max_dim=max_dim,
        max_mib=max_mib,
        sparse_library=sparse_library,
    )
    return model.response(reference, min_gap)
