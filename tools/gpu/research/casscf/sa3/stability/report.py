"""Validate and gather the small SA3 stability records for revision control."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def check(path, name):
    eig = read(path / 'refined' / f'{name}.json')
    step = read(path / 'checked' / f'{name}.json')
    history = eig['history']
    last = history[-1]
    replay = eig['replay']
    if (
        eig['dimension'] != 63784
        or last['residual'] > eig['tol']
        or step['residual'] > eig['tol']
        or abs(last['eig'] - step['relaxed']) > 1.0e-8
    ):
        raise ValueError(f'Insufficient eigenvector convergence for {name}')
    gauge = step['gauge']['relaxed'] - step['zero']['relaxed']
    if abs(gauge) > 1.0e-10:
        raise ValueError(f'Gauge invariance fails for {name}')
    samples = step['samples']
    trials = [x[side] for x in samples for side in ('minus', 'plus')]
    metric = dict(
        max_CI_residual=max(x['residual'] for x in trials),
        min_gap32=min(x['gap23'] for x in trials),
        min_CI_singular=min(x['min_ci_projection'] for x in trials),
        gauge_difference=gauge,
        max_projected_asymmetry=max(x['symmetry'] for x in history),
        max_replay_delta=max(map(abs, replay['delta'])),
        equal_weight_mean=float(np.mean(replay['energies'][:3])),
    )
    return dict(hessian=eig, displaced=step, checks=metric)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    d = parser.parse_args().path
    report = dict(
        endpoints={k: check(d, k) for k in ('full', 'seedC', 'seedD')},
        projected=read(d / 'crossing.json'),
        raw=read(d / 'raw.json'),
    )
    print(json.dumps(report, indent=2, allow_nan=False))
