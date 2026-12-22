"""Physical sign holonomy on identical H3 circles for FCI and both Dyall orders."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from cubic import Cubic
from fci_set.branching import h3_response as b
from verify import require


def pairs(q):
    p = b.Point(b.geometry(q), ['balanced'], [])
    x = Cubic(p.ref.data)
    p.pairs['cubic'] = b.Pair(p.ref.mol, p.ref.mo @ x.rot, x.masks, x.states, x.energies)
    return {k: p.pairs[k] for k in ('fci', 'balanced', 'cubic')}


def sign(path):
    links = np.array([np.diag(x.overlap(y)) for x, y in zip(path, path[1:] + path[:1])])
    gaps = [np.ptp(x.energies) for x in path]
    require(abs(links).min() > 0.85 and min(gaps) > 1.0e-7, 'unresolved path')
    return dict(
        phase_over_pi=(1 - np.sign(links).prod(axis=0)) / 2,
        min_abs_overlap=abs(links).min(),
        min_gap_Eh=min(gaps),
    )


def run():
    center = json.loads((BASE / 'fci_set/branching/results.json').read_text())['intersect']['fci']['xy_bohr']
    points = []
    for r in (2.0e-5, 7.0e-5, 2.0e-4):
        loop = [pairs(center + r * np.array([np.cos(t), np.sin(t)])) for t in np.arange(32) * np.pi / 16]
        scans = {n: {k: sign([x[k] for x in loop[:: 32 // n]]) for k in loop[0]} for n in (16, 32)}
        for k in loop[0]:
            require(np.array_equal(scans[16][k]['phase_over_pi'], scans[32][k]['phase_over_pi']), k)
        points.append(dict(radius_bohr=r, grids=scans))
        print(r, {k: v['phase_over_pi'] for k, v in scans[32].items()}, flush=True)
    return dict(center_bohr=center, points=points)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    report = run()
    with args.out.open('x') as f:
        print(json.dumps(report, indent=2, default=lambda x: x.tolist(), allow_nan=False), file=f)
