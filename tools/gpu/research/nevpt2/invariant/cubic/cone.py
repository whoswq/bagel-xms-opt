"""Physical third-order term at a charge-displaced conical intersection."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import root

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from cubic import Cubic
from fci_set.branching import h3_response as b
from verify import require


def point(xy):
    ref = b.reference(b.geometry(xy))
    x = Cubic(ref.data)
    pair = b.Pair(ref.mol, ref.mo @ x.rot, x.masks, x.states, x.energies)
    return pair, x, ref


def tangent(trial):
    pair, model, ref = trial
    r = model.response(ref)
    if np.ptp(pair.energies) < 1.0e-7:
        require(np.isnan(r['nac'][0, 1]).all() and np.isnan(r['gradients']).all(), 'spurious NAC')
    return r['numerator'].reshape(2, 2, 9), max(q['residual'] for q in r['info']['solves'])


def check(xy, center, value):
    levels = []
    for step in (4.0e-4, 2.0e-4):
        result = []
        for v in b.CART:

            def matrix(sign):
                ref = b.reference(b.geometry(xy) + sign * v * step)
                m = Cubic(ref.data)
                pair = b.Pair(ref.mol, ref.mo @ m.rot, m.masks, m.states, m.energies)
                return center.transport(pair)[0]

            result.append((matrix(1) - matrix(-1)) / (2 * step))
        levels.append(np.stack(result, axis=-1))
    levels.append((4 * levels[1] - levels[0]) / 3)
    err = np.array([np.max(abs(level - value)) for level in levels])
    require(err[-1] < 1.0e-7, err)
    return err


def run():
    data = json.loads((BASE / 'fci_set/branching/results.json').read_text())
    anchor = point(np.zeros(2))[0]
    result = root(
        lambda xy: b.gap_components(anchor.transport(point(xy)[0])[0]),
        np.zeros(2),
        tol=1.0e-9,
        options={'eps': 1.0e-8, 'maxfev': 40},
    )
    require(result.success and np.linalg.norm(result.fun) < 1.0e-10, 'crossing search failed')
    center = point(result.x)
    ref = data['intersect']['fci']
    fc = np.asarray(ref['xy_bohr'])
    m, res = tangent(center)
    edges = b.plane(m)[0]
    require(edges.min() > 0.1 and np.ptp(center[0].energies) < 1.0e-10, 'unresolved cone')
    out = dict(
        xy_bohr=result.x,
        distance_bohr=np.linalg.norm(result.x - fc),
        root_calls=result.nfev,
        energies_Eh=center[0].energies,
        z_residual=res,
        L_Eh_per_bohr=m,
        slopes_Eh_per_bohr=edges,
        relative_slope_error=edges / ref['slopes_Eh_per_bohr'] - 1,
        principal_angles_deg=b.angles(m, np.array(ref['L_Eh_per_bohr'])),
        fd_error_Eh_per_bohr=check(result.x, center[0], m),
        near=[],
    )
    for row in data['near']:
        xy = np.array(row['xy_bohr'])
        p = b.Point(b.geometry(xy), [], [])
        f = p.derivative('fci', False)[0]
        entry = dict(radius_bohr=row['radius_bohr'])
        for tag, q in [('same', xy), ('recentered', xy - fc + result.x)]:
            trial = point(q)
            d, residual = tangent(trial)
            comp = b.comparison('cubic', dict(p.pairs, cubic=trial[0]), dict(fci=f, cubic=d), 'fci')
            entry[tag] = dict(
                **comp, xy_bohr=q, energies_Eh=trial[0].energies, L_Eh_per_bohr=d, z_residual=residual
            )
        out['near'].append(entry)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    report = run()
    with args.out.open('x') as f:
        print(json.dumps(report, indent=2, default=lambda x: x.tolist(), allow_nan=False), file=f)
    print(report['distance_bohr'], report['principal_angles_deg'], report['relative_slope_error'])
    for row in report['near']:
        print(row['radius_bohr'], *(row[k].get('nac_relative_error') for k in ('same', 'recentered')))
