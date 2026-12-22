"""Audit the saved numerical tables and refit the ethylene grids without BAGEL or a GPU."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'


def check(ok, what):
    if not ok:
        raise ValueError(what)


def data(name):
    return json.loads((OUT / (name + '.json')).read_text())


def csv_rows(name):
    with (OUT / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))


def spectra():
    rows = csv_rows('points')
    summaries = csv_rows('metrics')
    check(len(rows) == len({(r['panel'], r['key']) for r in rows}) == 72, 'panel coverage')
    locations = dict(
        original='raw',
        transfer='transfer/raw',
        tracked='supplemental/tracked',
        control='supplemental/control',
    )
    for panel, file in locations.items():
        ref = json.loads((HERE.parent / 'fci_set' / (file + '.json')).read_text())['points']
        current = {r['key']: r for r in rows if r['panel'] == panel}
        check(current.keys() == {p['key'] for p in ref}, panel)
        for p in ref:
            r = current[p['key']]
            check(r['status'] == p['model_check']['status'] and int(r['failed']) == 0, r['key'])
            for m in ('xms', 'balanced', 'fci'):
                values = [float(r[m + '_S' + j + '_Eh']) for j in '01']
                np.testing.assert_allclose(values, p[m]['energies_Eh'], atol=1.0e-13, rtol=0)
            # Trace of the energy increment is independent of the chosen CAS basis.
            trace = sum(float(r[m + '_Eh']) for m in ('third00', 'third11'))
            diff = sum(float(r['cubic_S' + j + '_Eh']) - float(r['balanced_S' + j + '_Eh']) for j in '01')
            check(abs(trace - diff) < 1.0e-11, 'trace ' + r['key'])
    groups = {}
    for name in locations:
        groups[name] = [r for r in rows if r['panel'] == name]
    groups['tracked'] += [r for r in groups['original'] if not r['key'].startswith('H2O-')]
    groups['basis_control'] = groups.pop('control')
    for source, dest in (('original', 'matched'), ('transfer', 'transfer_matched')):
        groups[dest] = [r for r in groups[source] if r['status'] == 'matched']
        for r in groups[dest]:
            groups.setdefault(r['key'].split('-')[0], []).append(r)
    check(len(summaries) == 4 * len(groups), 'incomplete summaries')
    for r in summaries:
        group = groups[r['sample']]
        check(len(group) == int(r['count']), r['sample'])

        def errors(method):
            delta = np.array(
                [
                    [float(p[method + '_S' + i + '_Eh']) - float(p['fci_S' + i + '_Eh']) for i in '01']
                    for p in group
                ]
            )
            return 1000 * np.abs(np.column_stack([delta, np.diff(delta, axis=1)]))

        mae = errors(r['method'])
        diff = mae - errors('xms')
        for i, prop in enumerate(('S0', 'S1', 'gap')):
            check(abs(mae[:, i].mean() - float(r[prop + '_MAE_mEh'])) < 1.0e-10, prop)
            check(int((diff[:, i] < -1.0e-6).sum()) == int(r[prop + '_wins']), 'wins')
        check(abs(np.sqrt(np.mean(mae[:, 2] ** 2)) - float(r['gap_RMSE_mEh'])) < 1.0e-10, 'RMSE')
        check(abs(mae[:, 2].max() - float(r['gap_max_mEh'])) < 1.0e-10, 'largest error')
    print(len(rows), 'energy pairs and', len(summaries), 'group summaries verified')


def ethylene():
    test = data('ethylene')
    samples = test['samples']
    check(len(samples) == 9 * len(test['fits']) + 11, 'grid size')
    origin = np.zeros(2)
    for i, fit in enumerate(test['fits']):
        batch = samples[9 * i : 9 * i + 9]
        h = fit['halfwidth_rad']
        u, v = (np.array([p['q_rad'] for p in batch]) - origin).T / h
        d = [p['gaps_Eh']['cubic'] ** 2 for p in batch]
        entries = np.column_stack([np.ones(9), u, v, u * u, u * v, v * v])
        coeff = np.linalg.lstsq(entries, d, rcond=None)[0]
        a = np.array([[coeff[3], coeff[4] / 2], [coeff[4] / 2, coeff[5]]]) / h**2
        slopes = np.sqrt(np.linalg.eigvalsh(a))
        np.testing.assert_allclose(slopes, fit['slopes'], atol=1.0e-10, rtol=0)
        origin -= np.linalg.solve(a, coeff[1:3]) / (2 * h)
        np.testing.assert_allclose(origin, np.add(fit['origin_rad'], fit['step']), atol=1.0e-10, rtol=0)
    np.testing.assert_allclose(origin, test['offset_rad'], atol=1.0e-10, rtol=0)
    for p in samples:
        for m, e in p['energies_Eh'].items():
            check(abs(e[1] - e[0] - p['gaps_Eh'][m]) < 1.0e-13 and e[2] - e[1] > 0.16, m)
        d = p['diagnostics']
        check(max(d['xms']['residuals'] + [d['orbital_residual']]) <= 1.0e-10, 'stationarity')
    jac = data('ethylene_plane')['cubic']
    j = np.array(jac['gap_jacobian_Eh_per_bohr'])
    values = np.linalg.svd(j @ np.transpose(jac['tangent_bohr_per_rad']), compute_uv=False)[::-1]
    check(np.max(abs(values / slopes - 1)) < 1.0e-5, 'analytic plane')
    for j, ray in enumerate(test['rays']):
        observed = np.array([p['gaps_Eh']['cubic'] for p in samples[-10 + 2 * j : -8 + 2 * j]])
        check(np.max(abs(observed / (slopes[j // 2] * ray['radius_rad']) - 1)) < 0.00022, 'principal cut')
    print(len(samples), 'ethylene points, angular slopes', values, 'fit', slopes)


def valence():
    checks = data('reference_check')
    initial = data('valence_initial')['points']
    expanded = data('valence')['points']
    extra = data('valence65')['points']
    original = {p['key'] for p in csv_rows('points') if p['panel'] == 'original'}
    check(set(checks['regression']) == original, 'reference coverage')
    for key, p in checks['regression'].items():
        for method in ('RHF', 'CAS', 'XMS'):
            for label, n in [('states', 1 if method == 'RHF' else 2), ('gaps', int(method != 'RHF'))]:
                v = p[method][label]
                check(v['checked'] == n and v['failed'] == 0 and v['max_abs_Eh'] <= 1.0e-9, key)
        check(max(p['residuals'] + [p['orbital']]) <= 1.0e-10, key)
    expected = {k for k in original if k.startswith(('NH3-', 'H6-'))}
    check(set(checks['expanded']) == expected == {p['key'] for p in expanded}, 'expanded coverage')
    check(len(initial) == len(expanded) == 10 and len(extra) == 5, 'valence count')
    for test in checks['expanded'].values():
        check(test['orbital_gradient_norm_Eh'] < 1.0e-8, 'expanded stationarity')
        check(all(x['max_abs_Eh'] <= 1.0e-9 for x in test['energy'].values()), 'expanded spectrum')
    check({r['key'] for r in initial if r['failures']} == {r['key'] for r in extra}, 'first attempts')
    for rows in (expanded, extra):
        for row in rows:
            c = row['cubic_check']
            check(c['status'] == 'matched' and not row['failures'] and not c['failed'], row['key'])
            for m in ('fci', 'balanced', 'xms'):
                for i in (0, 1):
                    check(c[f'{m}_S{i}_Eh'] == row[m]['energies_Eh'][i], m)
            check(max(row['xms']['residuals']) <= 1.0e-10 and c['action_diff_Eh'] < 1.0e-12, row['key'])
        for mol in sorted({row['key'].split('-')[0] for row in rows}):
            sub = [row['cubic_check'] for row in rows if row['key'].startswith(mol + '-')]

            def gap(m):
                return np.array([c[m + '_S1_Eh'] - c[m + '_S0_Eh'] for c in sub])

            errors = np.array([1000 * abs(gap(m) - gap('fci')) for m in ('balanced', 'cubic', 'xms')])
            print(
                mol,
                rows[0]['reference']['nact'],
                'gap MAEs',
                errors.mean(axis=1),
                'cubic wins',
                int(sum(errors[1] + 1.0e-6 < errors[2])),
            )


def audit():
    for tag in ('duality', 'duality_repeat', 'sparse_check'):
        total = data(tag)['total']
        check(all(q['failed'] == 0 and q.get('max_fraction', 0) <= 1 for q in total.values()), tag)
        print(
            tag,
            'checked',
            sum(q['checked'] for q in total.values()),
            'abs_fallback',
            sum(q['abs_fallback'] for q in total.values()),
        )
    for file in sorted(OUT.glob('*device.json')):
        info = json.loads(file.read_text())
        check(info['devices'] == 1 and len(info['cases']) == 8, file)
        for key, p in info['cases'].items():
            check(all(q['failed'] == 0 for q in p['audit'].values()), key)
            for method in ('cpu', 'cuda'):
                runs = p['samples'][method]
                check(len(runs) == info['repeat'], key)
                for k, v in p['median'][method].items():
                    check(abs(np.median([s[k] for s in runs]) - v) < 1.0e-12, k)
        print(file.name, 'eight matched timing cases')


if __name__ == '__main__':
    spectra()
    ethylene()
    valence()
    audit()
