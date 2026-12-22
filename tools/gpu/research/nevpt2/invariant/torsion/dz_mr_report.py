"""Compare signed mirror splittings and verify the density-fitted CC and CI controls."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from dz_report import EV, KEYS, require, get, root_point
from validate import checks


def final(r, irrep, spin=0, dim=600):
    e = np.array(r['energies_Eh'])
    b, w = r['bond_dims'], r['discarded_weights']
    require(r['irrep'] == irrep and r['spin'] == spin and len(b) == len(w) == len(e) >= 6, 'sector')
    require(
        np.isfinite(e).all()
        and b[-1] == dim
        and abs(e[-1] - e[-2]) < {600: 5.0e-10, 1200: 1.0e-10, 1800: 1.0e-11}[dim],
        'sweeps',
    )
    if spin == 0:
        require(0.0 < r['cas_weight'] <= 1.0 and abs(r['total_weight'] - 1.0) < 1.0e-12, 'projector')
    return float(e[-1])


def estimate(row):
    """Return E(A') - E(A'') in hartrees. The triplet route is a separate composite."""
    values = {}
    changes = {}
    for method in ['common', 'relaxed']:
        states = row[method]
        e = np.array([final(z, i) for i, z in enumerate(states)])
        cas = np.array([z['cas_Eh'] for z in states])
        if method == 'common':
            require(np.max(abs(cas - row['cas_by_parity_Eh'])) < 1.0e-12, 'CAS ordering')
        # Use the same dimension in both models at candidate points. Other
        # angles serve only to bracket a sign change, on the initial schedule.
        if 'tight' in states[0]:
            refined = [z['tight'] for z in states]
            high = np.array([final(z, i, dim=1200) for i, z in enumerate(refined)])
            changes[method + '_600_to_1200'] = high - e
            if method == 'common':
                higher = np.array([final(z['larger'], i, dim=1800) for i, z in enumerate(states)])
                changes['common_1200_to_1800'] = higher - high
            states = refined
            e = high
        if method == 'relaxed':
            odd_singlet = e[1]
        w = np.array([z['cas_weight'] for z in states])
        q = (e - cas) * (1.0 - w)
        for suffix, pair in [('', e), ('_Q', e + q), ('_RQ', e + q / w)]:
            values[method + suffix] = pair[0] - pair[1]
    triplet = final(row['triplet'], 1, spin=2)
    even, odd = [z['cc'] for z in row['relaxed']]
    for i, z in enumerate([even, odd]):
        require(
            z['spin'] == i and z['irrep'] == i and abs(z['total'] - z['ccsd'] - z['triples']) < 1.0e-12, 'CC'
        )
    values['auxiliary'] = even['total'] - odd['total'] + triplet - odd_singlet
    return values, changes


def bracket(q, y):
    hits = np.flatnonzero(y[1:] * y[:-1] < 0)
    if not len(hits):
        return {}
    (i,) = hits
    x0 = q[i] - y[i] * (q[i + 1] - q[i]) / (y[i + 1] - y[i])
    return dict(low_deg=q[i], high_deg=q[i + 1], linear_zero_deg=x0)


def report(source, out, plot=False):
    line = get(Path(__file__).resolve().parent / 'ccpvdz/line43.json')
    theta = {k: line['methods'][k]['theta_deg'] for k in KEYS}
    pts = get(source)['points']
    angles = np.array([r['theta_deg'] for r in pts])
    require(np.array_equal(angles, sorted([81.0, 84.0, 86.0, *theta.values()])), 'geometries')
    data = []
    delta = {k: [] for k in ['common_600_to_1200', 'common_1200_to_1800', 'relaxed_600_to_1200']}
    for r in pts:
        q = r['theta_deg']
        baseline = root_point(line['points'], q)
        require(
            np.max(abs(np.sort(r['cas_by_parity_Eh']) - baseline['energies_Eh']['casscf'][:2])) < 1.0e-9,
            'common SA3 reference changed',
        )
        d, change = estimate(r)
        require(bool(change) == (q in theta.values()), 'missing larger bond dimension')
        if change:
            require(change.keys() == delta.keys(), 'missing numerical controls')
        for k, x in change.items():
            delta[k].append(x)
        data.append(
            dict(
                theta_deg=q,
                root=next((k for k, v in theta.items() if v == q), ''),
                **{k + '_eV': v * EV for k, v in d.items()}
            )
        )
    scores = []
    for key in d:
        y = np.array([r[key + '_eV'] for r in data])
        at = {k: abs(y[list(angles).index(t)]) for k, t in theta.items()}
        scores.append(
            dict(
                control=key,
                **{k + '_gap_eV': v for k, v in at.items()},
                closest=min(at, key=at.get),
                **bracket(angles, y)
            )
        )
    diagnostics = {}
    for k, v in delta.items():
        x = np.array(v)
        diagnostics[k] = dict(
            states=checks(abs(x).ravel().tolist()), signed_gaps=checks(abs(x[:, 0] - x[:, 1]).tolist())
        )
    out.mkdir(exist_ok=True, parents=True)
    for filename, rows in [('signed.csv', data), ('comparison.csv', scores)]:
        with (out / filename).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    (out / 'checks.json').write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + '\n')
    print(diagnostics)
    if plot:
        draw(data, theta, out)


def draw(rows, theta, out):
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
            'axes.linewidth': 0.9,
            'xtick.top': True,
            'ytick.right': True,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'legend.frameon': False,
        }
    )
    fig = plt.figure(figsize=(7.35, 4.32))
    ax = fig.add_axes([0.128, 0.16, 0.842, 0.72])
    x = [r['theta_deg'] for r in rows]
    ax.axhline(0, color='#222933', lw=0.95)
    for k, name, color in [
        ('cubic', 'Dyall (3)', '#006b74'),
        ('second', 'Dyall (2)', '#6454a6'),
        ('xms', 'XMS', '#b34712'),
    ]:
        ax.axvline(theta[k], color=color, lw=1, ls=':', alpha=0.9, zorder=0)
        ax.text(
            theta[k], 1.02, name, color=color, va='bottom', ha='center', transform=ax.get_xaxis_transform()
        )
    for k, name, color, style in [
        ('common', 'MR-CISD, SA3(4,3)', '#264779', 'o-'),
        ('relaxed', 'MR-CISD, SS(2,2)', '#a14621', 's--'),
        ('relaxed_Q', 'MR-CISD + Q, SS(2,2)', '#00705f', '^-.'),
    ]:
        ax.plot(
            x,
            [r[k + '_eV'] for r in rows],
            style,
            color=color,
            mfc='white',
            mew=1.2,
            ms=5.2,
            label=name,
            lw=1.6,
        )
    ax.legend(loc='lower left', fontsize=11)
    ax.set_xlim(80.7, 89.5)
    ax.set_ylim(-0.335, 0.26)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(which='both', direction='in', top=True, right=True)
    ax.set_xlabel(r'Bisector angle $\alpha$ (deg)')
    ax.set_ylabel(r"$E(^{1}A')-E(^{1}A'')$ (eV)")
    fig.savefig(out / 'splittings.png', dpi=450, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--plot', action='store_true')
    args = p.parse_args()
    report(args.source, args.out, args.plot)
