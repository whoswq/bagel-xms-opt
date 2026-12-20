"""Symmetric orbital displacements with and without equal-weight CI relaxation."""
import numpy as np
import scipy.linalg as la
from roots import SA3
from full import q
from validate import reduced_generator


def displaced(obj, solver, kr, mo, ell, theta):
    nc, na, no, a = obj.space
    u = la.expm(theta * kr)[:, :no]
    h = u.T @ mo @ u
    tmp = (u.T @ ell.reshape(2 * no, -1)).reshape(no, 2 * no, q)
    m = u.T @ tmp
    rho = np.einsum('iiP->P', m[:nc, :nc])
    enuc = obj.enuc
    core = (
        enuc
        + 2 * np.trace(h[:nc, :nc])
        + 2 * rho @ rho
        - np.einsum('ijP,ijP->', m[:nc, :nc], m[:nc, :nc])
    )
    ac = m[a, :nc].reshape(na, -1)
    aa = m[a, a].reshape(na * na, -1)
    he = h[a, a] + 2 * (aa @ rho).reshape(na, na) - ac @ ac.T
    ve = (aa @ aa.T).reshape(na, na, na, na)
    w, c, ham, res = solver.solve(he, ve)
    delta = core - obj.inactive
    nr = obj.states.shape[1]
    return dict(
        fixed=float(delta + np.trace(obj.states.T @ (ham - obj.ham) @ obj.states) / nr),
        relaxed=float(delta + sum(w[:nr] - obj.values[:nr]) / nr),
        residual=float(max(res)),
        min_ci_projection=float(min(la.svdvals(c[:, :nr].T @ obj.states))),
        gap01=float(w[1] - w[0]),
        gap12=float(w[2] - w[1]),
        gap23=float(w[3] - w[2]),
    )


def test(obj, solver, y, ray):
    nc = obj.space[0]
    kr, mo, ell = reduced_generator(obj, y)
    if solver.m == 10:
        zero = dict(fixed=0., relaxed=0., gap01=float(obj.values[1]-obj.values[0]))
        radii = (0.01, 0.005)
    else:
        zero = displaced(obj, solver, kr, mo, ell, 0.0)
        radii = (0.02, 0.01, 0.005)
    # A redundant active-active rotation probes the noise floor of a
    # complete CI re-solve. The fixed-coefficient value need not be zero.
    gauge = np.zeros_like(kr)
    gauge[nc, nc + 1], gauge[nc + 1, nc] = -1.0, 1.0
    null = displaced(obj, solver, gauge, mo, ell, 0.01)
    samples = []
    for h in radii:
        minus = displaced(obj, solver, kr, mo, ell, -h)
        plus = displaced(obj, solver, kr, mo, ell, h)
        row = dict(h=h, minus=minus, plus=plus)
        for key in ('fixed', 'relaxed'):
            row[key + '_curvature'] = (plus[key] + minus[key] - 2 * zero[key]) / h**2
            row[key + '_slope'] = (plus[key] - minus[key]) / (2 * h)
        samples.append(row)
    slope = float(y @ obj.grad)
    newton = None
    if ray > 0 and slope * slope / (2 * ray) > 1.0e-11:
        step = -slope / ray
        trial = displaced(obj, solver, kr, mo, ell, step)
        newton = dict(
            angle=step,
            predicted=0.5 * step * slope,
            actual=trial['relaxed'] - zero['relaxed'],
            gap_change=trial['gap01'] - zero['gap01'],
            trial=trial,
        )
    return dict(zero=zero, gauge=null, samples=samples, newton=newton)


def validate(obj, solver: SA3, mode):
    hv = obj.apply(mode)
    ray = float(mode @ hv)
    return dict(
        relaxed=ray,
        fixed=ray + float(mode @ obj.correction(mode)),
        gradient=float(mode @ obj.grad),
        residual=float(la.norm(hv - ray * mode)),
        **test(obj, solver, mode, ray)
    )
