"""Full Cartesian, weighted tangent, degeneracy and displaced-wavefunction checks."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from pyscf import gto
from scipy.optimize import brentq

from analytic import adjoint, exterior, pt, sacasscf
from analytic.adjoint import audit
from analytic.adjoint.density import symmetrize
from proof import h2
from response import herm
from scalar import krylov
from verify import compare, fixture, require


def _projection(x, v):
    return np.einsum('...ax,ax->...', x, v)


def _extrapolate(target, displaced, steps, degenerate=False):
    estimates, report = [], []
    for h in steps:
        plus, minus = (displaced(sign * h) for sign in (1, -1))
        if degenerate:
            diff = (plus[0] - minus[0][::-1]) / (2 * h)
            estimate = dict(slopes=diff)
        else:
            de, ov = ((p - m) / (2 * h) for p, m in zip(plus, minus))
            estimate = dict(slopes=de, nac=(ov - ov.T) * 0.5)
        estimates.append(estimate)
        report.append(
            dict(
                step_bohr=h, max_errors={k: float(np.max(abs(v - target[k]))) for k, v in estimate.items()}
            )
        )
    first, second = estimates
    extrapolation = {k: (4 * second[k] - first[k]) / 3 for k in first}
    errors = {k: float(np.max(abs(v - target[k]))) for k, v in extrapolation.items()}
    require(max(errors.values()) < 1.0e-8, 'displaced-state extrapolation')
    return dict(
        analytical={k: v.tolist() for k, v in target.items()},
        central=report,
        fourth_order_max_errors=errors,
    )


def _link(base, x, m0, m1, c0, c1):
    overlap = c0.T @ gto.intor_cross('int1e_ovlp', m0, m1) @ c1
    full = exterior.overlap(base, x, base.rot.T @ overlap @ x.rot)
    require(np.min(abs(full.diagonal())) > 0.99, 'lost displaced root')
    return full * np.sign(full.diagonal())


def _displaced(name, mc, base, reverse):
    v = np.zeros((mc.mol.natm, 3))
    if name == 'h3':
        v[0, 0] = 1.0
        target = dict(slopes=np.linalg.eigvalsh(_projection(reverse['numerator'], v)))
    else:
        v[-1] = [0.36, 0.8, 0.48] if name == 'water' else [0.0, 0.0, 1.0]
        target = dict(slopes=_projection(reverse['gradients'], v), nac=_projection(reverse['nac'], v))

    def displaced(step):
        other = audit.reference(name, step * v)
        new = pt.Surface(sacasscf.prepare(other).data, **audit.OPTIONS)
        if name == 'h3':
            return new.energies, None
        return new.energies, _link(base, new, mc.mol, other.mol, mc.mo_coeff, other.mo_coeff)

    return dict(direction=v.tolist(), **_extrapolate(target, displaced, [0.001, 0.0005], name == 'h3'))


def _rotation(mc, old, weights, reference):
    # Align the entire adiabatic basis, including arbitrary eigenvectors at degeneracy.
    m = old.m
    u = np.linalg.qr(np.random.default_rng(72).normal(size=(m, m)))[0]
    rotated = copy.copy(mc)
    rotated.ci = list(np.einsum('ji,jab->iab', u, mc.ci))
    test = adjoint.Adjoint(rotated, **audit.OPTIONS)
    y = test.surface
    overlap = (old.u @ old.v).T @ u @ y.u @ y.v
    got, _ = test.weighted(overlap.T @ weights @ overlap)
    return audit.vectors(got, reference)


def molecule(name):
    mc = audit.reference(name)
    obj = adjoint.Adjoint(mc, **audit.OPTIONS)
    base, resp = obj.surface, obj.response
    reverse = obj.all()
    n = mc.mol.natm
    forward = [base.direction(**resp.direction(v)) for v in np.eye(3 * n).reshape(-1, n, 3)]
    independent = krylov.solve(**resp.data, backend='moments', **audit.OPTIONS)
    expected = dict(energies=independent['energies'])
    for key in ('gradients', 'numerator', 'nac'):
        expected[key] = np.stack([q[key] for q in forward], axis=-1).reshape(reverse[key].shape)
    checks = audit.compare(reverse, expected, degenerate=name == 'h3')
    item = dict(
        energies_Eh=reverse['energies'].tolist(),
        numerator_Eh_bohr=reverse['numerator'].tolist(),
        reference=dict(
            natm=n, nmo=base.n, nact=base.a, electrons=base.occ, determinants=len(base.x), **reverse['info']
        ),
        checks=checks,
        forward_directions=len(forward),
    )
    if name != 'h3':
        item['gradient_translation_norm'] = float(np.linalg.norm(reverse['gradients'].sum(axis=1)))
        require(item['gradient_translation_norm'] < 1.0e-10, 'translation')
    if name != 'ethylene':
        w = np.random.default_rng(141).normal(size=(base.m, base.m))
        target = np.einsum('ij,ijax->ax', w, expected['numerator'])
        values, _ = obj.weighted(w)
        checks['weighted'] = audit.vectors(values, target)
        checks['rotated'] = _rotation(mc, base, w, target)
        item['displacements'] = _displaced(name, mc, base, reverse)
    return item


def pole():
    """Real H2 pole, RHF orbitals and all singlets, independent orbital tangent."""
    radius = brentq(lambda r: h2.pole(h2.rhf(r)[2])[0], 1.2, 1.35, xtol=1.0e-13)
    mf, c, data = h2.rhf(radius)
    gap, coupling = h2.pole(data)
    require(abs(gap) < 1.0e-10 and coupling > 0.03, 'pole not found')
    dh, dg, den, gamma = h2.tangent(mf, c, data)
    tan = dict(dh=dh, deri=dg, denuc=den, dci=np.zeros_like(data['ci']), gamma=gamma)
    results = dict(r_bohr=radius, denominator_Eh=gap, coupling_Eh=coupling, methods={})
    for order in (0, 'balanced'):
        options = dict(audit.OPTIONS, order=order)
        base = pt.Surface(data, **options)
        m = base.m
        num = np.zeros((m, m))
        for i, j in zip(*np.triu_indices(m)):
            seed = np.zeros_like(num)
            seed[i, j] = 1.0
            cot = adjoint.pullback(base, seed)
            num[i, j] = num[j, i] = sum(np.vdot(cot[k], v) for k, v in tan.items())
        split = base.energies[None, :] - base.energies[:, None]
        target = dict(
            slopes=num.diagonal(), nac=np.divide(num, split, out=np.zeros_like(num), where=split != 0)
        )
        check = compare(num, base.direction(**tan)['numerator'])

        def shifted(step):
            other, mo, d = h2.rhf(radius + step, (mf.mol, c))
            state = pt.Surface(d, **options)
            return state.energies, _link(base, state, mf.mol, other.mol, c, mo)

        result = _extrapolate(target, shifted, [0.00025, 0.000125])
        results['methods'][order] = dict(check=check, **result)
    return results


class _CaptureWave(pt.Surface):
    """Retain the independent physical tangent returned inside the old forward sweep."""

    def wave(self, tangent=None):
        result = super().wave(tangent)
        if tangent is not None:
            self.dx = result
        return result


def duality(order):
    """Test a formal differential on unrestricted tangent inputs and all eight classes."""
    rng = np.random.default_rng(803)
    data = fixture()
    ref = _CaptureWave(data, order=order, eta=1.0e-6, s=0.2)
    dc = rng.normal(size=ref.c.shape)
    dc -= data['ci'] @ herm(data['ci'].T @ dc)
    g = rng.normal(size=ref.fc.shape)
    tan = dict(
        dh=herm(rng.normal(size=ref.fc.shape)),
        deri=symmetrize(rng.normal(size=data['eri'].shape)),
        dci=dc,
        gamma=g - g.T,
        denuc=0.34,
    )
    weight = rng.normal(size=(ref.m, ref.m))
    reference = np.sum(weight * ref.direction(**tan)['numerator'])
    cot = adjoint.pullback(ref, weight)
    direct = sum(np.vdot(cot[k], v) for k, v in tan.items())

    # Auxiliary response callback: a linear combination of graph rows,
    # closed and SA Fock matrices, and each untransformed input.
    extra = {k: rng.normal(size=np.shape(val)) for k, val in tan.items()}
    x = rng.normal(size=ref.x.shape)
    f, fc = (rng.normal(size=ref.fc.shape) for _ in range(2))
    more = adjoint.pullback(ref, weight, extra=lambda _ref, _w: dict(**extra, x=x, f=f, fc=fc))
    dfc = pt._close(tan['dh'], tan['deri'], ref.p)
    d = ref.density(dc @ ref.u)
    df = dfc + pt._jk(tan['deri'], ref.sl, ref.dm) + pt._jk(data['eri'], ref.sl, d + d.T)
    expected = reference + np.vdot(x, ref.dx)
    expected += np.vdot(f, ref.rot.T @ df @ ref.rot) + np.vdot(fc, ref.rot.T @ dfc @ ref.rot)
    expected += sum(np.vdot(extra[k], v) for k, v in tan.items())
    value = sum(np.vdot(more[k], v) for k, v in tan.items())
    require(len(ref.classes) == 7 and len(ref.pairs) == 3, 'incomplete sectors')
    return dict(s=0.2, seed=803, base=compare(direct, reference), extra=compare(value, expected))


def guards():
    r = sacasscf.prepare(audit.reference('h3'))
    ref = pt.Surface(dict(r.data), **audit.OPTIONS)
    obj = adjoint.Adjoint.from_surface(r, ref)
    require(obj.response is r and obj.surface is ref, 'failed to reuse the fixed surface')
    tests = {
        'nonfinite': lambda: obj.weighted(np.full((2, 2), np.nan)),
        'weight_shape': lambda: obj.weighted(np.ones(2)),
        'complex': lambda: obj.weighted(1j * np.eye(2)),
        'negative_threshold': lambda: obj.all(min_gap=-1.0),
        'unknown_input': lambda: obj.weighted(np.eye(2), extra=lambda x, w: {'foo': w}),
        'bad_shape': lambda: obj.weighted(np.eye(2), extra=lambda x, w: {'fc': w}),
        'other_data': lambda: adjoint.Adjoint.from_surface(r, pt.Surface(dict(r.data, enuc=0.0))),
    }
    for name, func in tests.items():
        try:
            func()
        except ValueError:
            continue
        raise AssertionError('missing guard for ' + name)
    return dict(reused=True, rejected=list(tests))


def run(names):
    cases = {k: molecule(k) for k in names}
    return dict(
        environment=audit.environment(),
        options=audit.OPTIONS,
        cases=cases,
        checks=audit.combine(v['checks'] for v in cases.values()),
        h2=pole(),
        random={str(k): duality(k) for k in (0, 'balanced', 'extended')},
        guards=guards(),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--quick', action='store_true', help='skip the larger SA3 ethylene test')
    args = parser.parse_args()
    names = ['lih', 'water', 'h3', 'df_lih']
    if not args.quick:
        names.append('ethylene')
    report = run(names)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as stream:
            print(text, file=stream)
    else:
        print(text)
    if any(c['failed'] for c in report['checks'].values()):
        raise SystemExit(1)
