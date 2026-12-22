"""Test optimized kernels against unoptimized scalar contraction and physical symmetries."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scalar'), str(ROOT / 'proof')]
import accelerated
from paired import audit
from scalar import krylov
import verify
from proof import device
from validate import coupled, recurrence, require, error


def compare(data, target, expect=None):
    opt = dict(order='balanced', eta=1.0e-6, s=100.0)
    ref = krylov.solve(**data, **opt, backend='moments')
    first = accelerated.solve(**data, **opt)
    actual = first if target == 'cpu' else accelerated.solve(**data, **opt, device=target)
    labels = {}
    for name, left, right in [('vs_scalar', ref, first), ('vs_cpu', first, actual)]:
        labels[name] = audit(left, right)
        for key, value in labels[name].items():
            if value['failed']:
                raise AssertionError((name, key, value['failed']))
    u = verify.unitary(len(actual['energies']), 404)
    moved = accelerated.solve(**verify.rotate(data, u), **opt, device=target)
    check = require(error(moved['heff'], u.conj().T @ actual['heff'] @ u))
    extra = {} if expect is None else dict(nonadditivity_Eh=require(error(actual['heff'], expect)))
    return dict(
        **labels,
        **extra,
        rotation_Eh=check,
        energies_Eh=actual['energies'].tolist(),
        residual_Eh=float(actual['residual']),
        paired=actual['spin_pair'],
        ladder=actual['ladder_residual'],
        fallback=[k for k, v in actual['profile'].items() if 'fallback' in v]
    )


def checks(target):
    results = {}
    for name, data, _ in device.inputs():
        results[name] = compare(data, target)
    a = recurrence.radical(0.71)
    b = recurrence.radical(1.13)
    left, right = [accelerated.solve(**frag, device=target)['heff'] for frag in (a, b)]
    total = np.kron(left, np.eye(2)) + np.kron(np.eye(2), right)
    for name, data in zip(('singlet', 'triplet'), coupled(a, b)):
        results['two_radicals_' + name] = compare(data, target, total)
    return dict(device=target, order='balanced', s=100.0, eta=1.0e-6, cases=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    record = checks(args.device)
    with args.output.open('x') as f:
        print(json.dumps(record, indent=2, allow_nan=False), file=f)
