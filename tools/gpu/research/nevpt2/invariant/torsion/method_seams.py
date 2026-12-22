"""Locate each method's gap minimum on the same Cs cut, and test both splitting directions."""
import argparse
import json
from pathlib import Path
import numpy as np
from compare_ci import score, ref, c
from seam import OFFSETS_DEG, geometry, write_xyz


def load(path):
    return json.loads(path.read_text())


def save(path, d):
    with path.open('x') as f:
        print(json.dumps(d, default=lambda x: x.tolist(), indent=2, allow_nan=False), file=f)


def scan(args):
    model = args.model
    out = args.data
    origin = load(out / 'crossing.json')['root']
    center = args.work / f'center{model}'
    work = args.work / f'line{model}'
    work.mkdir(exist_ok=True)
    init = load(out / f'center{model}.json')
    with np.load(center / 'input.npz') as data:
        ci = data['ci']
    rows = {}

    def point(theta, twist=0.0):
        tag = f'{theta:.12f}_{twist:+.12f}'
        if tag in rows:
            return rows[tag]
        if abs(theta - origin) < 1.0e-12 and twist == 0:
            v = init
            overlaps = [1.0, 1.0]
        else:
            path = work / tag
            stored = work / (tag + '.json')
            if not stored.exists():
                atoms = [dict(atom=a, xyz=q.tolist()) for a, q in zip('CCHHHH', geometry(theta, twist))]
                v = score(args.build, args.probe, path, atoms, model)
                c.execute(path, 'overlap', args.build / 'overlap', center / 'ref', 'ref')
                s = np.fromfile(path / 'cross.bin').reshape(14, 14, order='F')
                with np.load(path / 'input.npz') as data:
                    v['link'] = ref.overlap(s, ci, data)
                save(stored, v)
            v = load(stored)
            require_grid = np.array([a['xyz'] for a in v['geometry_A']])
            c.require(np.linalg.norm(require_grid - geometry(theta, twist)) < 1.0e-11, 'grid has changed')
            overlaps = [min(v['link'][k + '_singular_values']) for k in ['active', 'cas']]
        t = v['tests']
        r = dict(
            theta_deg=theta,
            twist_deg=twist,
            overlap=overlaps,
            energies_Eh=v['energies_Eh'],
            integrated_max_Eh=t['integrated_vs_archive_xms_error_Eh'],
            integrated_Eh=t['integrated_xms_Eh'],
            gaps_Eh=v['gaps_Eh'],
            diagnostics=v['diagnostics'],
        )
        print('point', tag, overlaps, r['gaps_Eh']['xms'], r['gaps_Eh']['cubic'], flush=True)
        rows[tag] = r
        return r

    point(origin)
    for t, p in [(-0.1, 0.0), (0.1, 0.0), (0.0, -0.1), (0.0, 0.1)]:
        point(origin + t, p)
    results = {}
    for key in ('balanced', 'cubic', 'xms'):
        at = origin
        gap = lambda a, b=0.0: point(a, b)['gaps_Eh'][key]
        steps = []
        for radius in [0.1, 0.05, 0.01, 0.002, 0.0004, 0.0001, 0.00003]:
            value = gap(at)
            if value < 1.0e-9:
                break
            g0, g1 = gap(at - radius), gap(at + radius)
            # Linearize the signed gap using the derivative of the squared gap.
            der = (g1**2 - g0**2) / (4 * radius * value)
            if abs(der) < 1.0e-6:
                break
            move = np.clip(-value / der, -4.0, 4.0)
            steps.append(dict(theta_deg=at, gap_Eh=value, radius_deg=radius, move_deg=float(move)))
            at += move
            if abs(at - origin) > 12:
                raise ValueError('left local window')
        value = gap(at)
        tests = []
        for delta in [0.02, 0.01]:
            slopes = []
            for a, b in [(delta, 0.0), (0.0, delta)]:
                lo, hi = gap(at - a, -b), gap(at + a, b)
                slopes.append(
                    float(np.sqrt(max(0.0, (lo**2 + hi**2) * 0.5 - value**2)) / np.deg2rad(delta))
                )
            # Half the Hessian of the squared gap is J.T @ J at a crossing.
            mixed = sum(i * j * gap(at + i * delta, j * delta) ** 2 for i in (-1, 1) for j in (-1, 1))
            gram = np.diag(np.square(slopes))
            gram[0, 1] = gram[1, 0] = mixed / (8 * np.deg2rad(delta) ** 2)
            c.require(np.linalg.eigvalsh(gram)[0] > 0.0, 'degenerate splitting on this cut')
            tests.append(dict(halfwidth_deg=delta, slopes_Eh_per_rad=slopes, gram=gram))
        results[key] = dict(theta_deg=at, gap_Eh=value, steps=steps, delta_deg=at - origin, tests=tests)
        print('minimum', key, results[key], flush=True)
    for shift in OFFSETS_DEG:
        point(origin + shift)
    report = dict(model=model, root=origin, methods=results, points=list(rows.values()))
    save(out / f'line{model}.json', report)
    for k, r in results.items():
        if r['gap_Eh'] < 1.0e-9:
            write_xyz(geometry(r['theta_deg']), out / f'{k}{model}.xyz')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['build', 'probe', 'work', 'data']:
        parser.add_argument('--' + key, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument('--model', choices=('22', '43'), default='43')
    scan(parser.parse_args())
