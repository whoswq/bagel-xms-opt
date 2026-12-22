"""Replay scalar checks and tables from portable records, without wave functions."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANGLES = list(range(0, 91, 15))


def require(flag, detail):
    if not flag:
        raise ValueError(detail)


def get(path):
    return json.loads(path.read_text())


def spectrum(d, n):
    r = d['roots']
    require(
        d['spin_determinants'] == 9018009 and len(r) == n and d['orthogonality'] < 1.0e-9, 'FCI shape/metric'
    )
    require(
        all(
            x['converged']
            and x['residual_Eh'] < (1.0e-9 if n == 4 else 1.0e-8)
            and abs(x['spin_squared']) < 1.0e-9
            for x in r
        ),
        'FCI convergence/spin',
    )
    e = np.array([x['energy_Eh'] for x in r])
    require(np.all(np.diff(e) > 0) and np.isfinite(e).all(), 'FCI roots')
    return e


def errors(a, b):
    d = np.array(a) - np.array(b)
    return np.abs(d).tolist(), [abs((a[i] - a[j]) - (b[i] - b[j])) for i, j in combinations(range(len(d)), 2)]


def checks(d):
    return dict(
        checked=len(d), failed=sum(int(not (v <= 1.0e-9)) for v in d), abs_fallback=0, maximum_Eh=max(d)
    )


def check_right_angle(source, e, point):
    control = get(source / 'orthogonal.json')
    require(control['angle_deg'] == 90, 'expected right angle')
    for i, state in enumerate(control['singlets']):
        weights = np.square(state['local_coefficients'])
        projected = np.sum(np.square(point['roots'][i]['overlap']))
        require(
            abs(state['energy_Eh'] - e[i]) < 1.0e-9
            and abs(np.trace(weights) - state['ionic']) < 1.0e-12
            and abs(weights[0, 1] + weights[1, 0] - state['covalent']) < 1.0e-12
            and abs(projected - weights.sum()) < 1.0e-12
            and abs(projected + state['outside'] - 1.0) < 1.0e-12,
            'inconsistent character',
        )
    t = control['triplet']
    require(
        abs(t['spin_squared'] - 2.0) < 1.0e-9
        and t['residual_Eh'] < 1.0e-9
        and abs(t['energy_Eh'] - e[0] - control['E_triplet_minus_S0_Eh']) < 1.0e-9,
        'triplet check',
    )
    p = get(source / 'pyramid.json')
    xyz = np.array([a['xyz'] for a in p['geometry_A']])
    u, v = xyz[2] - xyz[3], xyz[4] - xyz[5]
    normal = np.cross(xyz[2] - xyz[0], xyz[3] - xyz[0])
    require(
        abs(u @ v) < 1.0e-12
        and abs(abs(normal[2]) / np.linalg.norm(normal) - np.sin(np.pi / 3)) < 1.0e-12
        and np.max(np.abs(np.linalg.norm(xyz[2:] - np.repeat(xyz[:2], 2, axis=0), axis=1) - 1.086)) < 1.0e-12
        and abs(np.linalg.norm(xyz[0] - xyz[1]) - 1.338) < 1.0e-12,
        'control geometry',
    )
    ep = spectrum(p['fci'], 4)
    require(abs(ep[1] - ep[0] - p['gaps_Eh']['fci']) < 1.0e-9, 'pyramidal gap')
    return dict(
        triplet_minus_S0_Eh=t['energy_Eh'] - e[0],
        S1_minus_S0_Eh=e[1] - e[0],
        S2_minus_S1_Eh=e[2] - e[1],
        tilted_S1_minus_S0_Eh=ep[1] - ep[0],
    )


def tables(source=HERE):
    data = get(source / 'full.json')
    points = data['points']
    require([q['angle_deg'] for q in points] == ANGLES, 'FCI grid')
    e = np.vstack([spectrum(d, 4) for d in points])
    require([d['angle_deg'] for d in data['independent']] == [0, 75], 'independent angles')
    independent = {}
    for r in data['independent']:
        angle = r['angle_deg']
        ae, ag = errors(e[ANGLES.index(angle), :3], spectrum(r, 3))
        w = r['squared_overlaps']
        require(len(w) == 3 and max(abs(np.array(w) - 1.0)) < 1.0e-8, 'independent starts disagree')
        independent[str(angle)] = dict(states=checks(ae), gaps=checks(ag), minimum_weight=min(w))
        require(max(ae + ag) <= 1.0e-9, 'independent energies disagree')
    labels = get(source / 'labels.json')
    require(
        [d['irrep'] for d in labels['roots']] == ['Ag', 'B1g', 'B1u', 'B3g']
        and [d['irrep'] for d in labels['cas']] == ['Ag', 'B1u', 'Ag'],
        'symmetry labels',
    )
    require(max(abs(e[0] - [d['energy_Eh'] for d in labels['roots']])) < 1.0e-9, 'symmetry energies')
    v = get(source / 'valence.json')
    require(
        not v['first_three_failed_angles'] and sorted(q['degrees'] for q in v['points']) == ANGLES,
        'valence roots',
    )
    frozen = {d['degrees']: np.array(d['mixed']['energy_Eh']) for d in v['points']}
    k = get(source / 'expansion.json')
    refs = {'22': get(source / 'reference.json'), '43': k, '44': k['trial44']}
    gap = (e[:, 1] - e[:, 0]) * 1.0e3
    torsion = (e[:, 0] - e[0, 0]) * 1.0e3
    rows, stats = [], []
    replay = [[], []]
    integrated = [[], []]
    failed = []
    for model, d in refs.items():
        records = sorted(d['points'], key=lambda r: r['angle_deg'])
        require([r['angle_deg'] for r in records] == ANGLES, 'model grid')
        y = {k: np.asarray([r['energies_Eh'][k] for r in records]) for k in records[0]['energies_Eh']}
        require(
            all(
                a.shape == (7, 3) and np.isfinite(a).all() and (np.diff(a, axis=1) >= 0).all()
                for a in y.values()
            ),
            'model shape/order',
        )
        matched = []
        for i, q in enumerate(points):
            p = q['projections'][model]
            O = np.asarray(p['overlap'])
            require(O.shape == (4, 3) and np.linalg.norm(O, 2) <= 1 + 1.0e-10, 'projection')
            require(max(p['basis_errors']) < 1.0e-10, 'integrals')
            if model == '22':
                require(np.linalg.norm(O - [r['overlap'] for r in q['roots']]) < 1.0e-12, 'projection replay')
            w2 = np.linalg.svd(O[:2], compute_uv=False)[-1] ** 2
            w3 = np.linalg.svd(O[:3], compute_uv=False)[-1] ** 2
            ok = bool(w2 >= 0.5 and e[i, 2] - e[i, 1] >= 1.0e-5)
            matched.append(ok)
            tests = records[i]['tests']
            a, b = errors(y['xms'][i], tests['integrated_xms_Eh'])
            integrated[0].extend(a)
            integrated[1].extend(b)
            if max(a + b) > 1.0e-9:
                failed.append((model, ANGLES[i]))
            weight = [''] * 3
            if 'dressed' in p:
                a, b = errors(y['cubic'][i], p['energies_Eh'])
                replay[0].extend(a)
                replay[1].extend(b)
                W = np.asarray(p['dressed'])
                require(
                    W.shape == (3, 3)
                    and np.linalg.norm(W, 2) <= 1 + 1.0e-10
                    and p['string_gram_error'] < 1.0e-9,
                    'physical graph',
                )
                weight = np.diag(W) ** 2
            row = dict(
                angle_deg=ANGLES[i],
                model=model,
                matched=int(ok),
                w2=w2,
                w3=w3,
                fci_twist_mEh=torsion[i],
                fci_gap_mEh=gap[i],
            )
            for j in range(3):
                row[f'fci_S{j}_Eh'] = e[i, j]
                row[f'cas_weight_S{j}'] = float(O[j] @ O[j])
                row[f'cubic_overlap2_S{j}'] = weight[j]
            for key, z in y.items():
                row[f'{key}_gap_error_mEh'] = (z[i, 1] - z[i, 0]) * 1.0e3 - gap[i]
                row[f'{key}_twist_error_mEh'] = (z[i, 0] - z[0, 0]) * 1.0e3 - torsion[i]
                row[f'{key}_gap_mEh'] = (z[i, 1] - z[i, 0]) * 1.0e3
            rows.append(row)
        for key, z in y.items():
            delta = (z - e[:, :3]) * 1.0e3
            err = delta[:, 1] - delta[:, 0]
            tw = delta[:, 0] - delta[0, 0]
            for sample, mask in [('all', np.ones(7, bool)), ('matched', np.asarray(matched))]:
                if sample == 'matched' and all(mask):
                    continue
                mae = lambda a: float(np.mean(np.abs(a[mask])))
                stats.append(
                    dict(
                        model=model,
                        method=key,
                        sample=sample,
                        n=int(mask.sum()),
                        S0_MAE_mEh=mae(delta[:, 0]),
                        S1_MAE_mEh=mae(delta[:, 1]),
                        gap_MAE_mEh=mae(err),
                        gap_RMSE_mEh=float(np.sqrt(np.mean(err[mask] ** 2))),
                        gap_max_mEh=float(max(abs(err[mask]))),
                        twist_MAE_mEh=mae(tw) if sample == 'all' else '',
                        twist90_mEh=torsion[-1] + tw[-1] if sample == 'all' else '',
                        twist90_error_mEh=tw[-1] if sample == 'all' else '',
                    )
                )
    report = dict(
        right_angle=check_right_angle(source, e[-1], points[-1]),
        FCI_states=len(e) * 4,
        max_residual_Eh=max(x['residual_Eh'] for r in points for x in r['roots']),
        max_spin_squared=max(abs(x['spin_squared']) for r in points for x in r['roots']),
        max_orthogonality=max(p['orthogonality'] for p in points),
        gap_mEh=gap.tolist(),
        twist_mEh=torsion.tolist(),
        max_frozen_gap_change_mEh=max(abs(1.0e3 * np.diff(frozen[a])[0] - g) for a, g in zip(ANGLES, gap)),
        iterations=[len(p['history']) for p in points],
        actions=[sum(r['actions'] for r in p['history']) for p in points],
        wall_s=[p['wall_s'] for p in points],
        peak_MiB=max(p['peak_MiB'] for p in points),
        independent=independent,
        cubic_replay=list(map(checks, replay)),
        integrated_xms=list(map(checks, integrated)),
        integrated_xms_failed_cases=failed,
    )
    require(not any(r['failed'] for r in report['cubic_replay']), 'energy checks')
    return rows, stats, report


def write(out, source=HERE):
    rows, stats, report = tables(source)
    out.mkdir(parents=True, exist_ok=True)
    for name, a in [('points', rows), ('metrics', stats)]:
        with (out / f'{name}.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=a[0].keys(), lineterminator='\n')
            w.writeheader()
            w.writerows(a)
    (out / 'checks.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--source', type=Path, default=HERE)
    a = p.parse_args()
    result = write(a.out, a.source)
    if result['integrated_xms_failed_cases']:
        raise SystemExit('XMS cross-run discrepancies recorded in checks.json')
