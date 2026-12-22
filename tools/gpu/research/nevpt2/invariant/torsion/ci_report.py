"""Verify the ethylene intersection records and rebuild the bidirectional gap comparison."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from validate import HERE, checks, errors, get, require


def fci_pair(row):
    energies = np.array([r['energy_Eh'] for r in row['roots']])
    require(
        all(abs(r['spin_squared']) < 1.0e-9 and r['residual_Eh'] < 1.0e-9 for r in row['roots']),
        'invalid FCI root',
    )
    require(abs(abs(energies[1] - energies[0]) - row['gap_Eh']) < 1.0e-12, 'FCI gap')
    if row['twist_deg'] == 0.0:
        require(np.linalg.norm(np.array(row['reflection']) - [-1, 1]) < 1.0e-9, 'wrong reflection pair')
        require(abs(energies[1] - energies[0] - row['even_minus_odd_Eh']) < 1.0e-12, 'gap sign')
    return np.sort(energies[:2])


def xyz(file, reference):
    rows = file.read_text().splitlines()
    require(rows[0] == '6' and ''.join(r.split()[0] for r in rows[2:]) == 'CCHHHH', file)
    a = np.array([list(map(float, r.split()[1:])) for r in rows[2:]])
    require(np.linalg.norm(a - reference) < 1.0e-12, file)


def verify_fci(source):
    x = get(source / 'crossing.json')
    root = x['points'][-1]
    xyz(source / 'fci.xyz', root['geometry_A'])
    for r in x['points']:
        fci_pair(r)
    a, b = x['points'][:2]
    require(a['even_minus_odd_Eh'] * b['even_minus_odd_Eh'] < 0 and root['gap_Eh'] < 1.0e-9, 'FCI bracket')
    j = []
    for t in x['derivative']:
        d = np.array(t['dH_Eh_per_rad'])
        j.append(np.array([d[:, 1, 1] - d[:, 0, 0], d[:, 0, 1] + d[:, 1, 0]]))
    require(np.linalg.norm(j[1] - j[0]) < 1.0e-5, 'step sensitivity')
    J = (4 * j[1] - j[0]) / 3
    require(
        np.linalg.norm(J - x['gap_jacobian_Eh_per_rad']) < 1.0e-12
        and np.linalg.svd(J, compute_uv=False)[1] > 1.0e-4,
        'FCI splitting',
    )
    for r in get(source / 'controls_rays.json').values():
        fci_pair(r)
        delta = np.deg2rad([r['theta_deg'] - root['theta_deg'], r['twist_deg']])
        require(abs(np.linalg.norm(J @ delta) - r['gap_Eh']) < 1.0e-7, 'FCI opening')
    three = get(source / 'three_roots.json')[-1]
    require(
        three['theta_deg'] == root['theta_deg'] and np.max(abs(fci_pair(three) - fci_pair(root))) < 1.0e-9,
        'third root control',
    )
    energies = sorted(r['energy_Eh'] for r in three['roots'])
    require(energies[2] - energies[1] > 1.0e-5, 'third root too close')
    other = get(source / 'random.json')
    rr = other['roots']
    require(
        len(rr) == 3
        and other['orthogonality'] < 1.0e-9
        and all(r['converged'] and abs(r['spin_squared']) < 1.0e-9 and r['residual_Eh'] < 1.0e-8 for r in rr),
        'random Davidson',
    )
    pairs = errors(energies, [r['energy_Eh'] for r in rr])
    diagnostics = dict(zip(('states', 'gaps'), map(checks, pairs)))
    require(not any(v['failed'] for v in diagnostics.values()), 'randomized FCI spectrum')
    ov = np.array([r['overlap'] for r in rr[:2]])
    ref = np.array(get(source / 'projections.json')['22']['overlap'])
    # The eigenvectors in the degenerate pair may undergo an arbitrary O(2) rotation.
    diff = np.linalg.norm(ov.T @ ov - ref.T @ ref)
    require(diff < 1.0e-8, 'FCI pair projected on the CAS')
    return root, dict(
        random_vs_three=diagnostics,
        projected_pair_difference=diff,
        third_gap_Eh=energies[2] - energies[1],
        jacobian=J.tolist(),
    )


def grid_checks(grid):
    delta = [[], []]
    for p in grid:
        for k, e in p['energies_Eh'].items():
            require(
                len(e) == 3 and min(np.diff(e)) >= 0 and abs(e[1] - e[0] - p['gaps_Eh'][k]) < 1.0e-12,
                'stored gap',
            )
        for a, b in zip(delta, errors(p['integrated_Eh'], p['energies_Eh']['xms'])):
            a.extend(b)
    result = dict(zip(('states', 'gaps'), map(checks, delta)))
    require(not any(x['failed'] for x in result.values()), 'XMS consistency')
    diag = [p['diagnostics'] for p in grid]
    return dict(
        integrated_xms=result,
        points=len(grid),
        minimum_overlap=min(min(p['overlap']) for p in grid),
        max_xms_residual=max(max(t['xms']['residuals']) for t in diag),
        max_orbital_residual=max(t['orbital_residual'] for t in diag),
        max_active_ci_residual=max(max(t['fci_residuals']) for t in diag),
    )


def opening(grid, method, record):
    q = record['theta_deg']

    def gap(a, b):
        (r,) = [p for p in grid if abs(p['theta_deg'] - q - a) < 1.0e-9 and abs(p['twist_deg'] - b) < 1.0e-9]
        return r['gaps_Eh'][method]

    require(gap(0.0, 0.0) == record['gap_Eh'] < 1.0e-9, 'predicted crossing')
    matrices = []
    for test in record['tests']:
        h = test['halfwidth_deg']
        stencil = np.array([[gap(i * h, j * h) ** 2 for j in (-1, 0, 1)] for i in (-1, 0, 1)])
        mixed = (stencil[0, 0] + stencil[2, 2] - stencil[0, 2] - stencil[2, 0]) / 8
        gram = np.diag([np.diff(z, n=2)[0] / 2 for z in [stencil[:, 1], stencil[1, :]]])
        gram[0, 1] = gram[1, 0] = mixed
        gram /= np.deg2rad(h) ** 2
        require(
            np.linalg.norm(gram - test['gram']) < 1.0e-12 and np.linalg.eigvalsh(gram)[0] > 0.0,
            'invalid gap metric',
        )
        matrices.append(gram)
    require(np.linalg.norm(matrices[0] - matrices[1]) < 1.0e-4, 'unstable gap metric')
    return np.sqrt(matrices[-1].diagonal()), np.sqrt(np.linalg.eigvalsh(matrices[-1])[0])


def angular_scan(source, root, out, diagnostics):
    """Keep the uniform seven-point cut separate from points selected by the solvers."""
    controls = get(source / 'controls_grid.json')
    require(len(controls) == 6, 'expected six displaced controls')
    models = {m: get(source / f'line{m}.json')['points'] for m in ('43', '22')}
    rows = []
    for x in sorted([root, *controls.values()], key=lambda r: r['theta_deg']):
        q = x['theta_deg']
        fci_pair(x)
        require(x['twist_deg'] == 0.0, 'wrong cut')
        row = dict(theta_deg=q, offset_deg=q - root['theta_deg'], fci_mEh=1000 * x['gap_Eh'])
        for m, points in models.items():
            (p,) = [z for z in points if z['theta_deg'] == q and z['twist_deg'] == 0.0]
            for method in ['balanced', 'cubic', 'xms', 'full_cubic']:
                row[method + m + '_mEh'] = 1000 * p['gaps_Eh'][method]
        rows.append(row)
    require(
        np.max(abs(np.array([r['offset_deg'] for r in rows]) - np.arange(-3, 4) / 2)) < 1.0e-10,
        'irregular angle grid',
    )
    for m in models:
        diagnostics[m]['uniform_MAE_mEh'] = {
            method: float(np.mean([abs(r[method + m + '_mEh'] - r['fci_mEh']) for r in rows]))
            for method in ['balanced', 'cubic', 'xms', 'full_cubic']
        }
    with (out / 'grid.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def report(source, out):
    root, diagnostics = verify_fci(source)
    q = root['theta_deg']
    rows = []
    for m in ['43', '22']:
        center = get(source / f'center{m}.json')
        line = get(source / f'line{m}.json')
        reverse = get(source / f'controls_{m}.json')
        require(
            line['root'] == q
            and line['points'][0]['energies_Eh'] == center['energies_Eh']
            and [a['xyz'] for a in center['geometry_A']] == root['geometry_A'],
            'inconsistent center',
        )
        weights = np.linalg.svd(get(source / 'projections.json')[m]['overlap'], compute_uv=False) ** 2
        require(min(weights) >= 0.5, 'missing state at FCI crossing')
        diagnostics[m] = grid_checks(line['points'])
        for name in ['balanced', 'cubic', 'xms']:
            r = line['methods'][name]
            pred = reverse[name + m]
            require(pred['theta_deg'] == r['theta_deg'] and pred['twist_deg'] == 0.0, 'control point')
            xyz(source / f'{name}{m}.xyz', pred['geometry_A'])
            fci_pair(pred)
            slopes, least = opening(line['points'], name, r)
            e = center['energies_Eh'][name][:2]
            rows.append(
                dict(
                    cas=m,
                    method=name,
                    weight_min=min(weights),
                    theta_deg=r['theta_deg'],
                    delta_deg=r['theta_deg'] - q,
                    gap_at_fci_mEh=(e[1] - e[0]) * 1000,
                    mean_error_at_fci_mEh=(np.mean(e) - np.mean(fci_pair(root))) * 1000,
                    residual_gap_Eh=r['gap_Eh'],
                    fci_gap_at_prediction_mEh=pred['gap_Eh'] * 1000,
                    slope_theta_Eh_rad=slopes[0],
                    slope_tau_Eh_rad=slopes[1],
                    min_slope_Eh_rad=least,
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    angular_scan(source, root, out, diagnostics)
    text = json.dumps(diagnostics, indent=2, allow_nan=False)
    (out / 'checks.json').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--source', type=Path, default=HERE / 'ci')
    args = p.parse_args()
    report(args.source, args.out)
