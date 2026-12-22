"""Exact separation using block-diagonal molecular integrals, including orbital mixing."""
import argparse
import json
from pathlib import Path

import numpy as np

import dyall
from verify import compare, fragments, rotate, state_check, unitary


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: v.item() if v.ndim == 0 else v for k, v in data.items() if k != 'cas_energies'}


def change_orbitals(data):
    n = len(data['h'])
    p, a = data['nclosed'], data['nact']
    r = np.eye(n)
    rng = np.random.default_rng(90)
    for idx in (slice(p), slice(p+a, n)):
        r[idx, idx] = np.linalg.qr(rng.normal(size=r[idx, idx].shape))[0]
    g = data['eri']
    for _ in range(4):
        g = np.tensordot(g, r, axes=(0, 0))
    return dict(data, h=r.T @ data['h'] @ r, eri=g)


def check(x, y, device, contraction):
    def solve(a):
        return dyall.solve(**a, device=device, contraction=contraction)
    cx, cy = solve(x), solve(y)
    u = unitary(4, 409)
    separated = change_orbitals(fragments(x, y))
    pair = solve(rotate(separated, u))

    def add(a, b):
        return u.conj().T @ (np.kron(a, np.eye(2)) + np.kron(np.eye(2), b)) @ u
    expected = add(cx['heff'], cy['heff'])
    parts = {}
    for key, actual in pair['sectors'].items():
        zero = np.zeros((2, 2))
        parts[key] = compare(actual, add(cx['sectors'].get(key, zero), cy['sectors'].get(key, zero)))
    return dict(heff=compare(pair['heff'], expected), sectors=parts,
                correction=compare(pair['delta'], add(cx['delta'], cy['delta'])),
                **state_check(pair['energies'], np.linalg.eigvalsh(expected)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path, help='xms benchmark output directory')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    lih, water = (load(args.inputs / name / 'input.npz') for name in ['lih', 'water'])
    out = dict(device=args.device)
    for method in ('full', 'shared'):
        out[method] = {name: check(lih, other, args.device, method)
                       for name, other in [('LiH+LiH', lih), ('LiH+water', water)]}
        print(method, {k: v['gaps'] for k, v in out[method].items()})
    with args.output.open('x') as stream:
        json.dump(out, stream, allow_nan=False, indent=2)
        stream.write('\n')
