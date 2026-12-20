"""D2 character projections of TPE SA3(8,8) determinant wavefunctions."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import scipy.linalg as la

from pairs import d2_weights
from symmetry import representation
from overlap import Snapshot, array, inner, occupations


def track(folder, u, ops):
    src = folder / 'snapshots'
    strings = tuple(occupations(src / f'{spin}.txt', 8) for spin in ('alpha', 'beta'))
    log = (folder / 'run.log').read_text()
    if 'CAS_FINAL ' not in log:
        raise ValueError(f'Unconverged {folder}')
    rejected = set(map(int, re.findall(r'ABCD_REJECT iter=(\d+)', log)))
    records = re.findall(r'ABCD_MACRO iter=(\d+).*? gap21=(\S+)', log)
    rows = []
    for label, gap in records:
        if int(label) in rejected:
            continue
        mo = array(src / f'{label}.mo', (778, 92))
        ci = array(src / f'{label}.ci', (3, 70, 70), order='C')
        states = {
            key: Snapshot(u @ (op @ mo), ci.copy(), strings).normalized(84)
            for key, op in ops.items()
        }
        matrices = {key: inner(states['I'], item, 84) for key, item in states.items()}
        rows.append(
            dict(
                iter=int(label),
                gap21=float(gap),
                D2_weights_C2xyz=d2_weights(matrices),
                C2x_diagonal=np.diag(matrices['C2x']).tolist(),
                C2x_pair_mixing=float(matrices['C2x'][1, 2]),
            )
        )
    return dict(rejected=sorted(rejected), accepted=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('common', type=Path)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    s = array(args.common / 'S.bin', (778, 778))
    h = array(args.common / 'H.bin', (778, 778))
    u = la.cholesky(s)
    config = json.loads((args.runs[0] / 'input.json').read_text())['bagel'][0]
    ops, _ = representation(config['geometry'], s, h)
    traces = {p.name: track(p, u, ops) for p in args.runs}
    print(json.dumps(traces, indent=2, allow_nan=False))
