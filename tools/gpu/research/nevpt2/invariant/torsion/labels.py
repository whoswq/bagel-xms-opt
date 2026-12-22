"""Determine D2h symmetries of four saved all-electron FCI roots at planar ethene.

From invariant/ run python -B -m torsion.labels WORK --output fresh.json with
the BAGEL orbital print and integral archives in WORK/refs/000 and the four
root*.npy arrays plus fci.json in WORK/full/000. C-C is z, the plane is xz.
The calculation uses only all-electron and CAS states at this geometry.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import fci
from scipy.sparse import csr_matrix

if __package__:
    from .inputs import read_molden
else:
    from inputs import read_molden


def require(test, why):
    if not test:
        raise ValueError(why)


def operation(mo, atoms, signs):
    """Map each AO by the nuclear permutation and the p-orbital parities."""
    coords = np.array([center['xyz'] for center in atoms])
    require(''.join(center['atom'] for center in atoms) == 'CCHHHH', 'expected ethylene atom order')
    distance = np.linalg.norm(coords[:, None, :] * signs - coords[None, :, :], axis=2)
    mapping = np.argmin(distance, axis=1)
    require(
        len(np.unique(mapping)) == 6 and np.max(distance.min(axis=1)) < 1.0e-12,
        'not a symmetry of this geometry',
    )
    starts = [0, 5, 10, 11, 12, 13]
    ao = np.zeros_like(mo)
    for i, j in enumerate(mapping):
        require(atoms[i]['atom'] == atoms[j]['atom'], 'atom types do not agree')
        phase = [1, 1, *signs] if i < 2 else [1]
        for k, val in enumerate(phase):
            ao[starts[j] + k, starts[i] + k] = val
    return np.linalg.solve(mo, ao @ mo)


def lift(op):
    """Take the exterior power near a diagonal sign matrix, retaining its derivative.

    Write R=D(I+K). On the 16-electron product there are 16 first-order
    terms. Antisymmetric projection does not increase the norm. Bound all
    omitted terms by the second derivative bound for (1+||K||)^16.
    """
    d = np.sign(np.diag(op))
    k = d[:, None] * op - np.eye(14)
    eps = np.linalg.norm(k, 2)
    tail = 120 * eps**2 * (1 + eps) ** 14
    require(tail < 1.0e-12, 'large off-diagonal MO action, evaluate the full exterior power')
    occ = fci.cistring.gen_occslst(range(14), 8)
    phase = np.prod(d[occ], axis=1)
    links = fci.cistring.gen_linkstr_index(range(14), 8)
    p, q, row, sgn = links.reshape(-1, 4).T
    col = np.repeat(np.arange(len(occ)), links.shape[1])
    gen = csr_matrix((sgn * k[p, q], (row, col)), shape=(len(occ), len(occ)))

    def apply(c):
        left = gen @ c
        right = left.T if np.array_equal(c, c.T) else (gen @ c.T).T
        return (c + left + right) * phase[:, None] * phase[None, :]

    return apply, float(eps), float(tail)


def label(chars):
    # Operation order x,y,z,inversion, with B1, B2 and B3 indexed by z,y,x.
    names = {(1, 1, 1): 'A', (-1, -1, 1): 'B1', (-1, 1, -1): 'B2', (1, -1, -1): 'B3'}
    signs = np.sign(chars)
    require(np.max(abs(abs(np.array(chars)) - 1)) < 1.0e-8, 'not an isolated D2h symmetry')
    return names[tuple(signs[:3])] + ('g' if signs[3] > 0 else 'u')


def run(work):
    refs, full = work / 'refs/000', work / 'full/000'
    setup = json.loads((refs / 'reference.json').read_text())['bagel'][0]
    require(setup['basis'] == 'sto-3g', 'unexpected AO basis')
    mo = read_molden(refs)
    with np.load(refs / 'input.npz') as z:
        h, g, cas = z['h'], z['eri'], z['ci']
    info = json.loads((full / 'fci.json').read_text())
    require(info['angle_deg'] == 0 and len(info['roots']) == 4, 'expected four all-electron roots')
    rows = []
    ids = fci.cistring.strs2addr(14, 8, np.array([255, 383], dtype=np.int64))
    for i, rec in enumerate(info['roots']):
        require(
            rec['converged'] and rec['residual_Eh'] < 1.0e-8 and abs(rec['spin_squared']) < 1.0e-9,
            'unconverged or non-singlet root',
        )
        c = np.load(full / f'root{i}.npy', mmap_mode='r')
        require(c.shape == (3003, 3003) and abs(np.linalg.norm(c) - 1) < 1.0e-10, 'invalid CI')
        link = c[np.ix_(ids, ids)].ravel() @ cas
        diff = float(np.linalg.norm(link - rec['overlap']))
        require(diff <= 1.0e-12, 'CAS and FCI archives are inconsistent')
        rows.append(
            dict(energy_Eh=rec['energy_Eh'], overlap_error=diff, characters=[], operation_residuals=[])
        )
    diagnostics = []
    occ = np.array([list(range(7)) + [j] for j in (7, 8)])
    cas_chars = []
    for name, signs in [
        ('C2x', (1, -1, -1)),
        ('C2y', (-1, 1, -1)),
        ('C2z', (-1, -1, 1)),
        ('inversion', (-1, -1, -1)),
    ]:
        op = operation(mo, setup['geometry'], signs)
        transformed = g
        for _ in range(4):
            transformed = np.tensordot(transformed, op, axes=(0, 0))
        ortho = np.linalg.norm(op.T @ op - np.eye(14))
        dh, dg = np.linalg.norm(op.T @ h @ op - h), np.linalg.norm(transformed - g)
        require(
            ortho <= np.sqrt(14) * 1.0e-12
            and dh <= np.linalg.norm(h) * 1.0e-12
            and dg <= np.linalg.norm(g) * 1.0e-12,
            'symmetry action inconsistent with integrals',
        )
        apply, eps, tail = lift(op)
        diagnostics.append(
            dict(
                name=name,
                orthogonality=ortho,
                h_error_Eh=dh,
                eri_error_Eh=dg,
                distance_to_sign=eps,
                exterior_remainder_bound=tail,
            )
        )
        m = np.linalg.det(op[occ[:, None, :, None], occ[None, :, None, :]])
        cas_chars.append([float(np.vdot(x, m @ x @ m.T)) for x in cas.T.reshape(-1, 2, 2)])
        for i, item in enumerate(rows):
            c = np.load(full / f'root{i}.npy', mmap_mode='r')
            y = apply(c)
            char = float(np.vdot(c, y))
            item['characters'].append(char)
            err = float(np.linalg.norm(y - np.sign(char) * c))
            require(err < 1.0e-6, 'CI is not a symmetry eigenvector')
            item['operation_residuals'].append(err)
    for item in rows:
        item['irrep'] = label(item['characters'])
    return dict(
        geometry='0 degrees, z along C-C and xz molecular plane',
        model='16 electrons in 14 spatial MOs, 9018009 determinants',
        operations=diagnostics,
        roots=rows,
        cas=[dict(irrep=label(chars), characters=chars.tolist()) for chars in np.array(cas_chars).T],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.work)
    with args.output.open('x') as out:
        print(json.dumps(result, indent=2, allow_nan=False), file=out)
