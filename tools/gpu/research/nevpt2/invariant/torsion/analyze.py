"""Project full 16-electron CI eigenvectors onto three independently optimized CAS models."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pyscf import fci

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubic import Cubic
from all_electron import NS, NORB, OCC, require

ANGLES = range(0, 91, 15)
MODELS = {'22': 'refs', '43': 'bigger', '44': 'larger'}


def lift(u, nc, na, n):
    """Overlaps between full alpha strings and closed+active strings (also beta)."""
    require(nc + n == OCC[0] and u.shape == (NORB, NORB), 'wrong particle or orbital count')
    occ = fci.cistring.gen_occslst(range(NORB), OCC[0])
    active = fci.cistring.gen_occslst(range(na), n) + nc
    columns = [np.linalg.det(u[occ[:, :, None], np.r_[np.arange(nc), a]]) for a in active]
    W = np.column_stack(columns)
    require(np.linalg.norm(W.T @ W - np.eye(len(active))) < 1.0e-10, 'nonorthogonal spin strings')
    return W


def model(root, folder, label):
    path = root / folder / label
    u = np.eye(NORB) if folder == 'refs' else np.fromfile(path / 'cross.bin').reshape((NORB, NORB), order='F')
    with np.load(path / 'input.npz') as b, np.load(root / 'refs' / label / 'input.npz') as a:
        h = u.T @ a['h'] @ u
        g = np.einsum('ai,bj,ck,dl,abcd->ijkl', u, u, u, u, a['eri'], optimize=True)
        errs = [
            np.linalg.norm(u.T @ u - np.eye(NORB)),
            abs(float(a['enuc'] - b['enuc'])),
            np.linalg.norm(h - b['h']),
            np.linalg.norm(g - b['eri']),
        ]
        require(max(errs) < 1.0e-10, 'orbital transformation')
        n = int(b['nelec'][0])
        require(tuple(b['nelec']) == (n, n), 'different spin sectors')
        W = lift(u, int(b['nclosed']), int(b['nact']), n)
        C = b['ci']
        require(np.linalg.norm(C.T @ C - np.eye(3)) < 1.0e-10, 'CAS normalization')
        return W, C, errs


def dressed(base, folder, label):
    """Restrict the exterior-power MO map to spin strings in the physical graph."""
    path = base / folder / label
    with np.load(path / 'input.npz') as z:
        m = Cubic(dict(z))
        nc, na, ne = int(z['nclosed']), int(z['nact']), int(z['nelec'][0])
        c = z['ci']
    u = np.eye(NORB) if folder == 'refs' else np.fromfile(path / 'cross.bin').reshape((NORB, NORB), order='F')
    occ = fci.cistring.gen_occslst(range(NORB), OCC[0])
    strings, idx = np.unique(m.masks.ravel(), return_inverse=True)
    ids = fci.cistring.strs2addr(NORB, OCC[0], strings.copy())
    idx = idx.reshape(m.masks.shape)
    q = u @ m.rot
    W = np.column_stack([np.linalg.det(q[occ[:, :, None], a]) for a in occ[ids]])
    err = np.linalg.norm(W.T @ W - np.eye(len(strings)))
    require(
        err < 1.0e-9 and np.linalg.norm(m.states.T @ m.states - np.eye(3)) < 1.0e-10, 'dressed normalization'
    )
    # The closed block has the same phase for both spins. Verify it cancels on the CAS.
    L = lift(u, nc, na, ne)
    t = L.T @ W[:, idx[: len(c), 0]]
    r = L.T @ W[:, idx[: len(c), 1]]
    require(
        np.linalg.norm(np.einsum('ai,bi->abi', t, r).reshape(len(c), -1) - np.eye(len(c))) < 1.0e-10,
        'CAS signs',
    )
    return W, idx, m.states, m.energies, err


def point(base, angle):
    label = f'{angle:03d}'
    path = base / 'full' / label
    data = json.loads((path / 'fci.json').read_text())
    require(data['angle_deg'] == angle and len(data['roots']) == 4, 'wrong FCI record')
    targets = {k: model(base, v, label) for k, v in MODELS.items()}
    overlaps = {k: [] for k in targets}
    fz = []
    with np.load(base / 'val' / f'{label}.npz') as z:
        idx, c = z['addr'], z['ci']
    for i, r in enumerate(data['roots']):
        x = np.load(path / f'root{i}.npy', mmap_mode='r')
        require(x.shape == (NS, NS), 'full FCI dimension')
        fz.append((c.reshape(len(c), -1) @ x[np.ix_(idx, idx)].ravel()).tolist())
        for k, (w, ci, errs) in targets.items():
            v = (w.T @ x @ w).ravel() @ ci
            if k == '22':
                require(np.linalg.norm(v - r['overlap']) < 1.0e-12, 'direct projection')
            overlaps[k].append(v.tolist())
    data['projections'] = {k: dict(overlap=v, basis_errors=targets[k][2]) for k, v in overlaps.items()}
    for k in ('22', '43'):
        w, idx, states, e, err = dressed(base, MODELS[k], label)
        overlaps = []
        for i in range(3):
            x = np.load(path / f'root{i}.npy', mmap_mode='r')
            t = (w.T @ x @ w)[idx[:, 0], idx[:, 1]]
            overlaps.append((t @ states).tolist())
        data['projections'][k].update(dressed=overlaps, energies_Eh=e.tolist(), string_gram_error=err)
    data['valence_overlap'] = fz
    return data


def summarize(d):
    return [np.round(np.sum(np.square(v['overlap']), axis=1), 4).tolist() for v in d['projections'].values()]


def independent_runs(base):
    independent = []
    for angle in (0, 75):
        label = f'{angle:03d}'
        job = base / 'jobs' / label
        record = json.loads((job / 'fci.json').read_text())
        record.setdefault('method', 'broad')
        record['squared_overlaps'] = []
        for i in range(3):
            x = np.load(job / f'root{i}.npy', mmap_mode='r')
            y = np.load(base / 'full' / label / f'root{i}.npy', mmap_mode='r')
            record['squared_overlaps'].append(float(np.vdot(x, y) ** 2))
        independent.append(record)
    return independent


def main(base, out):
    records = []
    for angle in ANGLES:
        d = point(base, angle)
        records.append(d)
        print(angle, summarize(d), flush=True)
    independent = independent_runs(base)
    out.write_text(
        json.dumps(dict(points=records, independent=independent), indent=2, allow_nan=False) + '\n'
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    main(a.base, a.out)
