#!/usr/bin/env python3
"""Compare RHF subspaces and SA2-CASSCF wavefunctions in the same AO basis.

Run on a local mirror of the cluster study with NumPy and one BLAS thread.
Raw snapshots must contain orbitals and determinant CI vectors in the same
orbital basis, before the natural-orbital rotation or after the final re-solve.
"""
import argparse
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np


def array(path, shape, order='F'):
    if path.stat().st_size != 8*math.prod(shape):
        raise ValueError(f'Wrong size: {path}')
    x = np.fromfile(path, dtype='<f8').reshape(shape, order=order)
    if not np.isfinite(x).all():
        raise ValueError(f'Nonfinite values: {path}')
    return x


def angle(left, right):
    """Sine of the largest principal angle without subtracting cos^2 from 1."""
    x, y = (np.linalg.qr(m, mode='reduced')[0] for m in (left, right))
    return float(np.linalg.norm(y - x @ (x.T @ y), 2))


def occupations(path, nact):
    bits = [int(x) for x in path.read_text().split()]
    rows = [[k for k in range(nact) if mask & (1 << k)] for mask in bits]
    if (not rows or any(not 0 <= x < 2**nact for x in bits)
            or len(set(bits)) != len(bits) or len(set(map(len, rows))) != 1
            or len(bits) != math.comb(nact, len(rows[0]))):
        raise ValueError(f'Invalid determinant strings in {path}')
    return np.array(rows, dtype=int)


def spin_overlaps(cross, closed, left, right):
    """All spin determinant overlaps via a common closed-shell Schur complement.

    Rotate only the closed rows/columns. Both spin determinants acquire
    the same sign, which cancels in their product. Keep small singular
    directions inside each minor instead of inverting a singular block.
    """
    u, s, vh = np.linalg.svd(cross[:closed, :closed])
    b = u.T @ cross[:closed, closed:]
    c = cross[closed:, :closed] @ vh.T
    k = int(np.count_nonzero(s > 1.e-4))
    reduced = cross[closed:, closed:] - (c[:, :k] / s[:k]) @ b[:k]
    if k < closed:
        reduced = np.block([[np.diag(s[k:]), b[k:]], [c[:, k:], reduced]])

    def minors(x, y):
        def indices(a):
            count = closed-k
            return np.concatenate((np.tile(np.arange(count), (len(a), 1)), a+count), axis=1)
        i, j = indices(x), indices(y)
        values = np.empty((len(i), len(j)))
        # Limit the workspace even if most closed orbitals have changed.
        for start in range(0, len(i), 8):
            block = reduced[i[start:start+8, None, :, None], j[None, :, None, :]]
            values[start:start+8] = np.linalg.det(block)
        return s[:k].prod()*values

    a = minors(left[0], right[0])
    b = a if all(np.array_equal(*pair) for pair in (left, right)) else minors(left[1], right[1])
    return a, b


def inner(x, y, closed):
    """Use BAGEL's beta-fast storage within each real CI state."""
    a, b = spin_overlaps(x.mo.T @ y.mo, closed, x.strings, y.strings)
    return np.einsum('iab,jab->ij', x.ci, a @ y.ci @ b.T)


@dataclass
class Snapshot:
    mo: np.ndarray
    ci: np.ndarray
    strings: tuple

    def normalized(self, closed):
        gram = inner(self, self, closed)
        if not np.allclose(gram, np.eye(len(gram)), atol=1.e-6, rtol=0):
            raise ValueError(f'Inconsistent orbitals or CI vectors: {gram}')
        self.ci /= np.sqrt(np.diag(gram))[:, None, None]
        return self


def compare(x, y, closed):
    overlap = np.abs(inner(x, y, closed))
    if not np.isfinite(overlap).all() or np.max(overlap) > 1. + 1.e-7:
        raise ValueError('Invalid normalized state overlap')
    return dict(active_sin_max=angle(x.mo[:, closed:], y.mo[:, closed:]),
                closed_sin_max=angle(x.mo[:, :closed], y.mo[:, :closed]),
                abs_overlap=overlap.tolist(),
                swap_preferred=bool(np.trace(overlap[:, ::-1]**2) > np.trace(overlap**2)))


def rhf(folder, root, cas):
    """Inspect the initial RHF subspaces before the active-space permutation."""
    sel = np.array(cas['active']) - 1
    nocc = cas['nclosed'] + len(sel)//2
    inactive = [j for j in range(nocc) if j not in sel]
    if len(inactive) != cas['nclosed']:
        raise ValueError('Inconsistent RHF and CAS dimensions')
    runs, data = {}, {}
    for name in ('cpu-fp64', 'gpu-fp64', 'cpu-high', 'gpu-high'):
        path = folder/(name+'.bin')
        if not path.exists():
            continue
        coeff = array(path, root.shape)
        data[name] = root @ coeff
        gram = data[name].T @ data[name]
        rms = np.linalg.norm(gram - np.eye(len(root)))/len(root)
        if rms > 1.e-10:
            raise ValueError(f'RHF orbitals fail the input orthogonality check: {path}')
        log = path.with_suffix('.log').read_bytes()
        (e, r, k), = re.findall(rb'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)', log)
        if not math.isfinite(float(e)) or not 0 <= float(r) < 1.e-10:
            raise ValueError(f'Unconverged RHF input: {name}')
        runs[name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          input_sha256=hashlib.sha256(path.with_suffix('.json').read_bytes()).hexdigest(),
                          log_sha256=hashlib.sha256(log).hexdigest(),
                          energy_Eh=float(e), residual=float(r), iterations=int(k),
                          orthogonality_rms=float(rms))
    pairs = {}
    for a, b in itertools.combinations(data, 2):
        x, y = data[a], data[b]
        pairs[f'{a}/{b}'] = dict(occupied_sin_max=angle(x[:, :nocc], y[:, :nocc]),
                                 closed_sin_max=angle(x[:, inactive], y[:, inactive]),
                                 active_sin_max=angle(x[:, sel], y[:, sel]),
                                 best_match_1based=(np.abs(x[:, sel].T @ y).argmax(axis=1)+1).tolist())
    return dict(overlap_sha256=hashlib.sha256((folder/'overlap.bin').read_bytes()).hexdigest(),
                active_1based=cas['active'], runs=runs, pairs=pairs)


class Trajectory:
    def __init__(self, folder, root, cas):
        self.directory = folder/'snapshots'
        self.root = root
        self.closed = cas['nclosed']
        self.nact = cas['nact']
        self.strings = tuple(occupations(self.directory/name, self.nact) for name in ('alpha.txt', 'beta.txt'))
        log = (folder/'run.log').read_text()
        self.rejected = set(map(int, re.findall(r'ABCD_REJECT iter=(\d+)', log)))
        self.steps = list(map(int, re.findall(r'ABCD_MACRO iter=(\d+)', log)))
        if self.steps != list(range(len(self.steps))):
            raise ValueError(f'Nonconsecutive macro records: {folder}')
        self.final = ('ABCD_FINAL ' in log and 'Second-order optimization converged.' in log
                      and 'EXCEPTION RAISED' not in log)
        if self.final:
            self.steps.append('final')

    def read(self, k):
        stem = self.directory/str(k)
        mo = array(stem.with_suffix('.mo'), (len(self.root), self.closed + self.nact))
        ci = array(stem.with_suffix('.ci'), (2, *map(len, self.strings)), order='C')
        return Snapshot(self.root @ mo, ci, self.strings).normalized(self.closed)


def study(folder, cas, rhf_only=False):
    path = folder/'rhf/overlap.bin'
    n = math.isqrt(path.stat().st_size//8)
    s = array(path, (n, n))
    if not np.allclose(s, s.T, atol=1.e-13, rtol=0):
        raise ValueError('Invalid AO overlap matrix')
    root = np.linalg.cholesky(s).T
    reference = rhf(folder/'rhf', root, cas)
    if rhf_only:
        if len(reference['runs']) != 4:
            raise ValueError('All four RHF inputs are required for the initial comparison')
        return reference
    out = dict(rhf=reference, within={}, between={})
    trajectories = {}
    for backend, letter in itertools.product(('cpu', 'gpu'), 'ABCD'):
        sub = folder/backend/letter
        if not (sub/'snapshots/0.ci').is_file():
            continue
        if not np.array_equal(array(sub/'snapshots/overlap.bin', (n, n)), s):
            raise ValueError(f'AO metric differs in {sub}')
        tag = f'{backend}-{letter}'
        mode = 'fp64' if letter in 'AC' else 'high'
        expected = reference['runs'][f'{backend}-{mode}']['sha256']
        if 'ABCD_MO sha256=' + expected not in (sub/'run.log').read_text():
            raise ValueError(f'Unexpected RHF orbitals in {sub}')
        run = trajectories[tag] = Trajectory(sub, root, cas)
        last = None
        out['within'][tag] = []
        for k in run.steps:
            current = run.read(k)
            if last is not None:
                out['within'][tag].append(dict(start=prev, end=k, rejected=k in run.rejected,
                                               **compare(last, current, run.closed)))
            if k not in run.rejected:
                prev, last = k, current

    # One changed factor per edge. Compare both trial steps, including
    # rejections, by raw iteration number. Pair the actual endpoints separately.
    pairs = [(f'{b}-{i}', f'{b}-{j}') for b in ('cpu', 'gpu') for i, j in ('AB', 'CD', 'AC', 'BD')]
    pairs += [(f'cpu-{i}', f'gpu-{i}') for i in 'ABCD']
    for left, right in pairs:
        if left not in trajectories or right not in trajectories:
            continue
        a, b = trajectories[left], trajectories[right]
        rows = []
        for k in a.steps:
            if k in b.steps:
                rows.append(dict(step=k, left_rejected=k in a.rejected, right_rejected=k in b.rejected,
                                 **compare(a.read(k), b.read(k), a.closed)))
        out['between'][f'{left}/{right}'] = rows
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='directory containing rhf/, cpu/ and gpu/')
    parser.add_argument('--rhf-only', action='store_true', help='write the four input fingerprints and subspaces')
    args = parser.parse_args()
    cases = json.loads(Path(__file__).resolve().parents[1].joinpath('energy_suite.json').read_text())
    print(json.dumps(study(args.folder, cases['ta']['input'][-1], args.rhf_only), indent=2, allow_nan=False))
