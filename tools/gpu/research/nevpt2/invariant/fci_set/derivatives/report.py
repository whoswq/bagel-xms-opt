"""Rebuild pointwise and aggregate derivative comparisons without quantum chemistry software."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ('g0', 'g1', 'abs_d01', 'gap_gradient')
METHODS = ('balanced', 'xms')


def check(value, reason):
    if not value:
        raise ValueError(reason)


def estimate(p, method):
    results = []
    for rec in p['finite_nac']:
        h = rec['step_bohr']
        label = str(int(h * 1.0e6))
        a, b = [p['points'][q + label] for q in ('plus', 'minus')]
        check(abs(a['bohr'] - b['bohr'] - 2 * h) < 1.0e-12, 'step size')
        if method == 'xms':
            d = np.asarray(rec['d01'])
            sign = 1 if np.vdot(d, p['analytical']['d01']) >= 0 else -1
            nac = sign * d[-1, 2]
            values = [x['xms']['energies_Eh'] for x in (a, b)]
        else:
            x, y = [np.asarray(t[method + '_link']) for t in (a, b)]
            check(min(*x.diagonal(), *y.diagonal()) > 0.99, 'phase or overlap')
            nac = (x[0, 1] - x[1, 0] - y[0, 1] + y[1, 0]) / (4 * h)
            values = [
                t['fci']['energies_Eh'][:2] if method == 'fci' else t[method + '_balanced_Eh']
                for t in (a, b)
            ]
        results.append(np.r_[np.subtract(*values) / (2 * h), nac])
    fd = p['finite'][method]
    rich = (4 * results[1] - results[0]) / 3
    for key, y in zip(('large', 'small', 'richardson'), [*results, rich]):
        np.testing.assert_allclose(fd[key], y, atol=1.0e-12, rtol=0.0)
    return rich


def targets(values):
    a, b, d = values
    return np.array([a, b, abs(d), b - a])


def evaluate(record, source):
    row = record['central']
    xms = record['analytical']
    for x in [row, *record['points'].values()]:
        f = x['fci']
        check(
            max(f['residuals_Eh']) < 1.0e-10
            and max(map(abs, f['spin_squared'])) < 1.0e-10
            and min(np.diff(f['energies_Eh'])) > 1.0e-3,
            'FCI convergence',
        )
        check(max(x['cas_difference_Eh'], x['balanced_difference_Eh']) <= 1.0e-9, 'DF spectra')
    for x in record['points'].values():
        check(
            x['cross']['minimum_singular_value'] > 0.99 and x['cross']['transpose_error'] < 1.0e-11,
            'MO overlap',
        )
    check(
        len(xms['z']) == 4
        and all(max(x['orbital_rms'], x['scaled_ci_rms']) < 1.0e-10 for x in xms['z']),
        'XMS Z vector',
    )
    check(np.max(abs(np.add(xms['d01'], xms['d10']))) < 1.0e-7, 'NAC antisymmetry')
    check(np.max(abs(np.sum(xms['gradients'], axis=1))) < 1.0e-7, 'gradient translation')
    np.testing.assert_allclose(
        row['analytic_xms'], np.r_[np.asarray(xms['gradients'])[:, -1, 2], xms['d01'][-1][2]]
    )
    spectra = dict(
        fci=row['fci']['energies_Eh'][:2], xms=xms['energies_Eh'], balanced=row['pyscf_balanced_Eh']
    )
    for method, energies in spectra.items():
        delta = np.subtract(energies, source[method]['energies_Eh'])
        check(max(np.max(abs(delta)), np.ptp(delta)) <= 1.0e-9, 'central spectrum')
    values = dict(fci=targets(estimate(record, 'fci')))
    for method in METHODS:
        values[method] = targets(row['analytic_' + method])
        np.testing.assert_allclose(
            record['errors'][method], (values[method] - values['fci'])[:3], atol=1.0e-12, rtol=0.0
        )
    result = dict(key=record['key'], length_A=record['length_A'])
    for i, target in enumerate(NAMES):
        for method, v in values.items():
            result[f'{method}_{target}'] = v[i]
            if method != 'fci':
                result[f'{method}_{target}_error'] = v[i] - values['fci'][i]
    for method in ('xms', 'pyscf', 'bagel'):
        fd = targets(estimate(record, method))
        analytic = values['xms' if method == 'xms' else 'balanced']
        for i, target in enumerate(NAMES[:3]):
            result[f'{method}_{target}_abs_fd_difference'] = abs(fd[i] - analytic[i])
    return result


def write(out, name, rows):
    with (out / name).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def report(paths, inputs, out):
    sources = {x['key']: x for x in json.loads(inputs.read_text())['points']}
    points = []
    for path in paths:
        db = json.loads(path.read_text())
        check(db['steps_bohr'] == [0.001, 0.0005], 'step definition')
        for p in db['points']:
            points.append(evaluate(p, sources[p['key']]))
    check(
        sorted(x['key'] for x in points) == sorted(k for k in sources if k.startswith(('LiH-', 'H4-'))),
        'expected five geometries per species',
    )
    out.mkdir()
    stats = []
    for group in ('LiH', 'H4', 'all'):
        rows = [r for r in points if group == 'all' or r['key'].startswith(group + '-')]
        for name in (*NAMES, 'both_gradients'):
            targets_ = NAMES[:2] if name == 'both_gradients' else (name,)
            a, b = [np.asarray([x[f'{m}_{t}_error'] for x in rows for t in targets_]) for m in METHODS]
            for m, v, u in (('balanced', a, b), ('xms', b, a)):
                stats.append(
                    dict(
                        group=group,
                        target=name,
                        method=m,
                        n=len(v),
                        mean_signed=v.mean(),
                        mae=abs(v).mean(),
                        rmse=np.sqrt((v**2).mean()),
                        max_abs=abs(v).max(),
                        wins=np.count_nonzero(abs(v) < abs(u)),
                    )
                )
            print(group, name, 'MAE', abs(a).mean(), abs(b).mean())
    write(out, 'points.csv', points)
    write(out, 'metrics.csv', stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lih', type=Path, default=HERE / 'raw.json')
    p.add_argument('--h4', type=Path, default=HERE / 'h4.json')
    p.add_argument('--inputs', type=Path, default=HERE.parent / 'raw.json')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    report([a.lih, a.h4], a.inputs, a.out)
