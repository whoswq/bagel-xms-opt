"""Re-evaluate the all-electron FCI gap at displaced and predicted intersections."""
import argparse
import json
from pathlib import Path

from seam import OFFSETS_DEG, evaluate, locate, snapshot, require


def run(base, out, mode):
    final = locate(base)[-1]
    theta = snapshot(final)['theta_deg']
    if mode == 'grid':
        cases = {f'grid{d:+.1f}': (theta + d, 0.0) for d in OFFSETS_DEG}
    elif mode == 'rays':
        cases = {
            'tilt_minus': (theta - 0.1, 0.0),
            'tilt_plus': (theta + 0.1, 0.0),
            'twist_plus': (theta, 0.1),
        }
    else:
        methods = json.loads((out / f'line{mode}.json').read_text())['methods']
        cases = {name + mode: (r['theta_deg'], 0.0) for name, r in methods.items() if r['gap_Eh'] < 1.0e-9}
    results = {}
    for name, (q, p) in cases.items():
        folder = base / name
        if not (folder / 'result.json').exists():
            evaluate(folder, q, final, twist=p)
        row = snapshot(folder)
        require(abs(row['theta_deg'] - q) < 1.0e-8 and row['twist_deg'] == p, 'different control')
        results[name] = row
    with (out / f'controls_{mode}.json').open('x') as f:
        print(json.dumps(results, indent=2, allow_nan=False), file=f)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('data', type=Path)
    p.add_argument('mode', choices=('rays', '43', '22', 'grid'))
    a = p.parse_args()
    run(a.work, a.data, a.mode)
