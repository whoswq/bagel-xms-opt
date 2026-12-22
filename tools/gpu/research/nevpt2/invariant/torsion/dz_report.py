"""Rebuild ethylene cc-pVDZ comparisons from portable scalar records (NumPy only)."""
import argparse
import csv
from pathlib import Path
import json

import numpy as np

from ci_report import errors, get, grid_checks, opening, require, xyz

HERE = Path(__file__).resolve().parent
EV = 27.211386245988
KEYS = ('xms', 'second', 'cubic')


def coords(path, q):
    # Recover the moving H pair from the identical rigid frame used for the STO-3G cut.
    a = np.loadtxt(HERE / 'ci/fci.xyz', skiprows=2, usecols=(1, 2, 3))
    bisector = a[2:4].mean(axis=0) - a[0]
    t = np.deg2rad(q)
    a[2:4, 0] = np.linalg.norm(bisector) * np.sin(t)
    a[2:4, 2] = a[0, 2] + np.linalg.norm(bisector) * np.cos(t)
    xyz(path, a)
    return a


def distance(a, b):
    x, y = a - a.mean(axis=0), b - b.mean(axis=0)
    u, _, v = np.linalg.svd(x.T @ y)
    u[:, -1] *= np.sign(np.linalg.det(u @ v))
    return dict(
        aligned_rmsd_A=np.linalg.norm(x @ u @ v - y) / np.sqrt(len(x)),
        max_displacement_fixed_A=np.max(np.linalg.norm(a - b, axis=1)),
    )


def root_point(points, q):
    (r,) = [p for p in points if p['theta_deg'] == q and p['twist_deg'] == 0.0]
    return r


def repeats(source, folder=None):
    """Replay the saved independent reruns or compare newly computed single points."""
    if folder is None:
        rows = get(source / 'repeat.json')
    else:
        rows = []
        for m in ('43', '22'):
            (f,) = (folder / (m + '-path')).glob('*/both.json')
            rows.append(dict(model=m, point=get(f)))
    require([r['model'] for r in rows] == ['43', '22'], 'repeat models')
    maximum = 0.0
    for row, k in zip(rows, ['cubic', 'xms']):
        line = get(source / ('line' + row['model'] + '.json'))
        q = line['methods'][k]['theta_deg']
        p = row['point']
        require(p['theta_deg'] == q and p['twist_deg'] == 0.0, 'repeat point')
        grid_checks([p])
        ref = root_point(line['points'], q)
        for method in ('casscf', *KEYS):
            diffs = errors(ref['energies_Eh'][method], p['energies_Eh'][method])
            for key, values in zip(('states', 'gaps'), diffs):
                top = max(values)
                require(top <= 1.0e-9, 'repeat changed energies')
                if 'checks' in row:
                    require(top == row['checks'][method][key]['max_abs_Eh'], 'repeat diagnostics')
                maximum = max(maximum, top)
    print('Largest difference in independent reruns (Eh)', maximum)


def controls(source, m, methods, centers):
    ctrl = get(source / f'controls{m}.json')
    a = ctrl['anchor']
    for check in [a['pt2_check'], a['cubic_check'], *[ctrl[k]['cached_check'] for k in ['xms', 'cubic']]]:
        for key in ['states', 'gaps']:
            z = check[key]
            require(
                z['checked'] == 3 and z['failed'] == z['abs_fallback'] == 0 and z['max_abs_Eh'] <= 1.0e-9,
                'repeat',
            )
    tests = {}
    for k in ['xms', 'cubic']:
        data = ctrl[k]
        require(data['theta_deg'] == methods[k]['theta_deg'], 'wrong uncontracted point')
        change = np.diff(data['full_cubic_Eh'])[0] - centers[k]['gaps_Eh']['cubic']
        require(abs(change * 1000 - data['cubic_gap_change_mEh']) < 1.0e-10, 'uncontracted check')
        tests[k] = 1000 * EV * change
    variants = get(source / f'variants{m}.json')
    other = {}
    for code, shift, sssr in [('zero', 0.0, True), ('imag_0.1', 0.1, True), ('msmr_0.2', 0.2, False)]:
        other[code] = {}
        for k in KEYS:
            (v,) = [r for r in variants if r['root'] == k and r['shift_Eh'] == shift and r['sssr'] == sssr]
            e = v['energies_Eh']
            require(
                v['theta_deg'] == methods[k]['theta_deg']
                and len(e) == 3
                and min(np.diff(e)) >= 0
                and len(v['residuals']) == 3
                and max(v['residuals']) < 1.0e-10,
                'XMS variant',
            )
            other[code][k] = EV * (e[1] - e[0])
    return dict(uncontracted_minus_contracted_gap_meV=tests, xms_variants_gap_eV=other)


def model(source, m, summary, curve):
    line = get(source / f'line{m}.json')
    pts, methods = line['points'], line['methods']
    d = grid_checks(pts)
    require(d == line['diagnostics'] and line['model'] == m and d['minimum_overlap'] > 0.8, 'grid')
    require(
        d['max_orbital_residual'] <= 1.0e-10
        and d['max_active_ci_residual'] <= 1.0e-11
        and d['max_xms_residual'] < 1.0e-10,
        'convergence',
    )
    d['min_third_separation_Eh'] = min(e[2] - e[1] for r in pts for e in r['energies_Eh'].values())
    d['max_dyall_residual'] = max(r['diagnostics']['dyall']['residual'] for r in pts)
    require(d['min_third_separation_Eh'] > 0.025 and d['max_dyall_residual'] < 1.0e-9, 'isolation or solver')
    require(
        all(p['tests']['mos'] == 48 and p['tests']['max_cas_spectrum_error_Eh'] <= 1.0e-9 for p in pts),
        'wrong orbital space or CAS spectrum',
    )
    q = {k: methods[k]['theta_deg'] for k in KEYS}
    centers = {k: root_point(pts, v) for k, v in q.items()}
    base = coords(source / f'xms{m}.xyz', q['xms'])
    d['theta_deg'] = q
    d['versus_xms'] = {}
    for k in KEYS:
        r = centers[k]
        rec = methods[k]
        require([t['halfwidth_deg'] for t in rec['tests']] == [0.02, 0.01], 'missing step check')
        slopes, least = opening(pts, k, rec)
        step_error = np.linalg.norm(np.subtract(*[t['gram'] for t in rec['tests']]))
        geom = coords(source / f'{k}{m}.xyz', q[k])
        delta = q[k] - q['xms']
        dist = distance(geom, base) if k != 'xms' else dict(aligned_rmsd_A=0.0, max_displacement_fixed_A=0.0)
        if k != 'xms':
            d['versus_xms'][k] = dict(
                delta_deg=delta,
                **dist,
                gap_here_by_xms_eV=EV * r['gaps_Eh']['xms'],
                gap_at_xms_eV=EV * centers['xms']['gaps_Eh'][k],
            )
        summary.append(
            dict(
                cas=m,
                method=k,
                theta_deg=q[k],
                delta_vs_xms_deg=delta,
                rmsd_vs_xms_A=dist['aligned_rmsd_A'],
                mean_pair_Eh=np.mean(r['energies_Eh'][k][:2]),
                residual_gap_Eh=rec['gap_Eh'],
                **{j + '_gap_eV': EV * r['gaps_Eh'][j] for j in KEYS},
                slope_theta_Eh_rad=slopes[0],
                slope_tau_Eh_rad=slopes[1],
                min_slope_Eh_rad=least,
                metric_step_difference_Eh2_rad2=step_error,
            )
        )
    d.update(controls(source, m, methods, centers))
    degrees = range(81, 94) if m == '43' else range(73, 90)
    for angle in sorted(set(degrees) | set(q.values())):
        p = root_point(pts, angle)
        curve.append(
            dict(
                cas=m,
                theta_deg=angle,
                root=next((k for k in KEYS if angle == q[k]), ''),
                **{k + '_gap_eV': EV * p['gaps_Eh'][k] for k in KEYS},
            )
        )
    return d


def report(source, out):
    out.mkdir(parents=True, exist_ok=True)
    summary, curve = [], []
    d = {m: model(source, m, summary, curve) for m in ['43', '22']}
    d['change_43_minus_22_deg'] = {k: d['43']['theta_deg'][k] - d['22']['theta_deg'][k] for k in KEYS}
    pairs = get(source / 'pairs.json')
    require([r['theta_deg'] for r in pairs] == list(range(81, 90)), 'shared geometries')
    for r in pairs:
        for n, key in [(2, 'low_pair_weights'), (3, 'all_weights')]:
            singular = np.linalg.svd(np.array(r['reference_overlap'])[:n, :n], compute_uv=False)
            require(
                np.linalg.norm(singular**2 - r[key]) < 1.0e-12
                and r['orthogonality'] < 1.0e-12 * np.sqrt(48),
                'between-model reference overlaps',
            )
    d['min_pair_weight'] = min(min(r['low_pair_weights']) for r in pairs)
    for name, rows in [('summary', summary), ('cut', curve)]:
        with (out / (name + '.csv')).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    (out / 'comparison.json').write_text(json.dumps(d, indent=2, allow_nan=False) + '\n')
    print('CAS(4,3) vs XMS', d['43']['versus_xms'])
    print('Change in angle from (2,2) to (4,3)', d['change_43_minus_22_deg'])
    return curve


def plot(curve, out):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MultipleLocator

    plt.rcParams.update(
        {
            'font.family': 'STIXGeneral',
            'mathtext.fontset': 'stix',
            'font.size': 12,
            'axes.labelsize': 13,
            'axes.titlesize': 14,
            'xtick.top': True,
            'ytick.right': True,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'axes.linewidth': 0.9,
            'legend.frameon': False,
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.0))
    fig.subplots_adjust(left=0.083, right=0.982, bottom=0.162, top=0.78, wspace=0.20)
    for m, ax in zip(('43', '22'), axs):
        data = [r for r in curve if r['cas'] == m]
        q = [r['theta_deg'] for r in data]
        root = {r['root']: r for r in data if r['root']}
        for k in ['xms', 'cubic']:
            r = root[k]
            other = 'xms' if k == 'cubic' else 'cubic'
            ax.vlines(r['theta_deg'], 0, r[other + '_gap_eV'], lw=0.85, ls=':', color='#677381', zorder=0)
        for k, label, style, col in [
            ('xms', 'XMS-CASPT2', '^--', '#B34712'),
            ('second', 'Dyall, second order', 'o:', '#6857A6'),
            ('cubic', 'Dyall, through third order', 's-', '#006C72'),
        ]:
            ax.plot(
                q,
                [r[k + '_gap_eV'] for r in data],
                style,
                color=col,
                lw=1.6,
                mew=1.1,
                ms=4.6,
                mfc='white',
                label=label,
            )
            ax.plot(root[k]['theta_deg'], root[k][k + '_gap_eV'], style[0], color=col, ms=5.4)
        ax.set_title(f"CAS({m[0]},{m[1]})", pad=6)
        ax.set_xlabel(r'Bisector angle $\alpha$ (deg)')
        ax.set_xlim(min(q) - 0.6, max(q) + 0.6)
        ax.set_ylim(-0.035 if m == '43' else -0.055, 0.61 if m == '43' else 1.05)
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_major_locator(MultipleLocator(0.1 if m == '43' else 0.2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which='both', top=True, right=True, direction='in')
    axs[0].set_ylabel(r'$S_1-S_0$ gap (eV)')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', ncol=3, bbox_to_anchor=(0.53, 1.005))
    fig.savefig(out / 'gaps.png', dpi=450, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--plot', action='store_true')
    p.add_argument('--repeat', type=Path, help='independent work directory with one point per model')
    a = p.parse_args()
    if a.repeat or (a.source / 'repeat.json').exists():
        repeats(a.source, a.repeat)
    rows = report(a.source, a.out)
    if a.plot:
        plot(rows, a.out)
