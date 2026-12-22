"""Compare FCI and the archived BAGEL models after a full change of determinant coordinates."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import lift, require
from seam import locate, mol_at, snapshot
from torsion.inputs import read_molden


def evaluate(base, model):
    folder = base / ('center' + model)
    ci = locate(base)[-1]
    x = snapshot(ci)
    mol = mol_at(np.array(x['geometry_A']))
    m = read_molden(folder)
    with np.load(folder / 'input.npz') as b, np.load(ci / 'orbitals.npz') as a:
        u = a['mo'].T @ mol.intor_symmetric('int1e_ovlp') @ m
        g = np.einsum('ai,bj,ck,dl,abcd->ijkl', u, u, u, u, a['eri'], optimize=True)
        errors = [
            float(v)
            for v in (
                np.linalg.norm(u.T @ u - np.eye(14)),
                abs(a['enuc'] - b['enuc']),
                np.linalg.norm(u.T @ a['h'] @ u - b['h']),
                np.linalg.norm(g - b['eri']),
            )
        ]
        require(
            all(
                e <= 1.0e-12 * max(1.0, np.linalg.norm(v))
                for e, v in zip(errors, [np.eye(14), b['enuc'], b['h'], b['eri']])
            ),
            errors,
        )
        W = lift(u, int(b['nclosed']), int(b['nact']), int(b['nelec'][0]))
        ov = []
        for i in (0, 1):
            state = np.load(ci / f'state{i}.npy', mmap_mode='r')
            ov.append(((W.T @ state @ W).ravel() @ b['ci']).tolist())
        orbitals = np.sign(a['sig'])
        refl = u.T @ (orbitals[:, None] * u)
        leak = np.linalg.norm(refl[: int(b['nclosed']), int(b['nclosed']) :])
    weights = np.linalg.svd(ov, compute_uv=False) ** 2
    return dict(basis_errors=errors, overlap=ov, principal_weights=weights.tolist(), mirror_mixing_core=leak)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    a = parser.parse_args()
    result = {m: evaluate(a.work, m) for m in ['22', '43']}
    print(result)
    with a.out.open('x') as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
