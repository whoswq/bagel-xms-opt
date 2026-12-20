"""Compare the lowest five singlets of TPE using full many-electron overlaps."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import scipy.linalg as la

from roots import SA3, projected
from symmetry import representation
from overlap import Snapshot, angle, inner, occupations, spin_overlaps


def d2_weights(matrices):
    """Project the state diagonals onto the four D2 characters."""
    irreps = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    chars = np.array([np.diag(matrices[key]) for key in ('I', 'C2x', 'C2y', 'C2z')])
    weights = {str(t): (np.array((1,) + t) @ chars / 4.0).tolist() for t in irreps}
    if min(min(w) for w in weights.values()) < -1.0e-9:
        raise ValueError('Negative irrep weight')
    return weights


def metrics(left, right):
    m = inner(left, right, 84)
    pair = m[1:3, 1:3]
    s = la.svdvals(pair)
    # Project into the *complete* CAS on the opposite side. Summing squared
    # amplitudes over all its determinants distinguishes missing orbital
    # support from a change of order among higher-energy singlet roots.
    a, b = spin_overlaps(left.mo.T @ right.mo, 84, left.strings, right.strings)
    left_in_right = np.square(a.T @ left.ci @ b).sum(axis=(1, 2))
    right_in_left = np.square(a @ right.ci @ b.T).sum(axis=(1, 2))
    if (
        min(
            np.min(left_in_right - np.square(m).sum(axis=1)),
            np.min(right_in_left - np.square(m).sum(axis=0)),
        )
        < -1.0e-9
    ):
        raise ValueError('Five-root projection exceeds the full CAS weight')
    return dict(
        signed=m.tolist(),
        pair_singular=s.tolist(),
        mean_pair_weight=float(s @ s / 2),
        left_in_right_CAS=left_in_right.tolist(),
        right_in_left_CAS=right_in_left.tolist(),
        root012_singular=la.svdvals(m[:3, :3]).tolist(),
        active_sin=angle(left.mo[:, 84:], right.mo[:, 84:]),
    )


def analyze(abcd, common, solver, solved):
    s = np.fromfile(abcd / 'rhf/overlap.bin').reshape(778, 778)
    h = np.fromfile(common / 'H.bin').reshape(s.shape)
    u = la.cholesky(s)
    config = json.loads((abcd / 'cpu/C/input.json').read_text())['bagel'][0]
    ops, checks = representation(config['geometry'], s, h)
    strings = tuple(occupations(abcd / f'cpu/C/snapshots/{x}.txt', 8) for x in ('alpha', 'beta'))
    trials = {k: projected(solver, np.load(common / f'projection/cpu-{k}.npz')) for k in 'CD'}
    for trial in solved:
        a = np.load(trial)
        trials[trial.stem] = (a['mo'], a['det'], json.loads(str(a['report'])))
    files, reports = {}, {}
    for k, (mo, ci, report) in trials.items():
        reports[k] = report
        files[k] = {
            sym: Snapshot(u @ (op @ mo), ci.copy(), strings).normalized(84)
            for sym, op in ops.items()
        }
    results = {}
    for left, right in itertools.combinations_with_replacement(files, 2):
        matches = {sym: metrics(files[left]['I'], files[right][sym]) for sym in ops}
        best = max(matches, key=lambda k: matches[k]['mean_pair_weight'])
        results[f'{left}/{right}'] = dict(best=best, all=matches)
        if left == right:
            matrices = {sym: matches[sym]['signed'] for sym in ops}
            reports[left]['D2_weights_C2xyz'] = d2_weights(matrices)
    return dict(csf_sha256=solver.sha256, operations=checks, roots=reports, pairs=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('abcd', type=Path)
    parser.add_argument('common', type=Path)
    parser.add_argument('table', type=Path)
    parser.add_argument('solved', nargs='*', type=Path)
    args = parser.parse_args()
    result = analyze(args.abcd, args.common, SA3(args.table), args.solved)
    print(json.dumps(result, indent=2, allow_nan=False))
