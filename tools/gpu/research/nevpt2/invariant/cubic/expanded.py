"""Three-state LiH2+ sensitivity check, kept separate from the two-state panel."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubic.panel import Cubic, TABLE, compare, oracle, require, state_check


def run(root):
    rows = json.loads((TABLE / 'transfer/expanded.json').read_text())['points']
    require(len(rows) == 4, 'incomplete scan')
    gaps = {}
    points = []
    for row in rows:
        with np.load(root / row['key'] / 'input.npz') as z:
            data = dict(z)
        require(max(row['xms']['residuals'] + [row['orbital_residual']]) <= 1.0e-10, row['key'])
        x = Cubic(data)
        full = Cubic(data, order=0, plan=x.plan)
        require(len(x.energies) == 3, row['key'])
        audit = {
            k: state_check(np.linalg.eigvalsh(m.second), row[k]['energies_Eh'])
            for k, m in [('balanced', x), ('full', full)]
        }
        e = dict(
            balanced=row['balanced']['energies_Eh'],
            cubic=x.energies.tolist(),
            full_cubic=full.energies.tolist(),
            xms=row['xms']['energies_Eh'],
        )
        for k, values in e.items():
            gaps.setdefault(k, []).append(np.diff(values) - np.diff(row['fci_Eh']))
        points.append(
            dict(
                key=row['key'],
                fci_Eh=row['fci_Eh'],
                energies_Eh=e,
                check=audit,
                min_weight=min(row['pair_weights']),
                action=compare(x.image, oracle(x)),
            )
        )
    mae = {k: (1000 * np.mean(np.abs(g), axis=0)).tolist() for k, g in gaps.items()}
    return dict(gaps=['S1-S0', 'S2-S1'], mae_mEh=mae, points=points)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    report = run(args.root)
    print(report['mae_mEh'])
    with args.out.open('x') as f:
        print(json.dumps(report, indent=2, allow_nan=False), file=f)
