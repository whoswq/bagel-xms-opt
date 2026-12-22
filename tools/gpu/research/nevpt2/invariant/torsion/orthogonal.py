"""Covalent/ionic character of the singlets and an independent triplet at a rigid right angle."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import fci, lib
from inputs import verified_basis
from all_electron import NORB, require


def localize(folder, h):
    """Align the two reference orbitals to the carbon p axes normal to each CH2 plane."""
    atoms = json.loads((folder / 'reference.json').read_text())['bagel'][0]['geometry']
    _, (mol, s, mo) = verified_basis(folder, atoms, h)
    xyz = mol.atom_coords()
    loc = np.zeros((NORB, 2))
    for i in range(2):
        p = np.cross(xyz[1 - i] - xyz[i], xyz[2 + 2 * i] - xyz[3 + 2 * i])
        ids = [mol.search_ao_label('C 2p' + d)[i] for d in 'xyz']
        loc[ids, i] = p / np.linalg.norm(p)
    require(np.linalg.norm(loc.T @ s @ loc - np.eye(2)) < 1.0e-12, 'expected orthogonal p axes')
    left, sv, right = np.linalg.svd(mo[:, 7:9].T @ s @ loc)
    return left @ right, sv**2


def triplet(h, g, en):
    """Davidson in the M_S=1 sector with a triplet diradical start. Check S^2 separately."""
    tic = perf_counter()
    occ = (9, 7)
    dim = tuple(fci.cistring.num_strings(NORB, n) for n in occ)
    trial = np.zeros(dim)
    trial[0, 0] = 1.0
    solver = fci.direct_spin1.FCISolver()
    solver.conv_tol_residual = 5.0e-10
    solver.verbose = 0
    trace = []

    def step(info):
        row = dict(
            iteration=info['icyc'] + 1, energy_Eh=float(info['e'][0] + en), norm_Eh=float(info['dx_norm'][0])
        )
        trace.append(row)
        print(row, flush=True)

    e, x = solver.kernel(
        h,
        g,
        NORB,
        occ,
        ci0=trial,
        ecore=en,
        nroots=1,
        pspace_size=0,
        max_cycle=100,
        max_space=45,
        max_memory=12500,
        lindep=1.0e-23,
        tol=1.0e-12,
        callback=step,
    )
    op = solver.absorb_h1e(h, g, NORB, occ, 0.5)
    y = solver.contract_2e(op, x, NORB, occ)
    res = np.linalg.norm(y - (e - en) * x)
    ss = fci.spin_op.spin_square0(x, NORB, occ)[0]
    require(solver.converged and abs(ss - 2.0) < 1.0e-9 and res < 1.0e-9, 'triplet check')
    return dict(
        energy_Eh=float(e),
        spin_squared=float(ss),
        residual_Eh=float(res),
        history=trace,
        weight=float(x[0, 0] ** 2),
        determinants=int(np.prod(dim)),
        wall_s=perf_counter() - tic,
        threads=lib.num_threads(),
    )


def calculate(base):
    folder = base / 'refs/090'
    with np.load(folder / 'input.npz') as data:
        h, g, en = data['h'], data['eri'], float(data['enuc'])
        require(int(data['nclosed']) == 7 and int(data['nact']) == 2, 'wrong CAS')
    rot, sv = localize(folder, h)
    path = base / 'full/090'
    roots = json.loads((path / 'fci.json').read_text())['roots']
    idx = fci.cistring.strs2addr(NORB, 8, np.array([255, 383]))
    states = []
    for j, r in enumerate(roots[:3]):
        x = np.load(path / f'root{j}.npy', mmap_mode='r')
        block = rot.T @ x[np.ix_(idx, idx)] @ rot
        w11 = float(block[0, 1] ** 2 + block[1, 0] ** 2)
        w20 = float(block[0, 0] ** 2 + block[1, 1] ** 2)
        require(abs(w11 + w20 - np.sum(np.square(r['overlap']))) < 1.0e-11, 'projection closure')
        states.append(
            dict(
                energy_Eh=r['energy_Eh'],
                covalent=w11,
                ionic=w20,
                outside=1 - w11 - w20,
                local_coefficients=block.tolist(),
            )
        )
    print(states, flush=True)
    t = triplet(h, g, en)
    return dict(
        angle_deg=90,
        local_p_weights=sv.tolist(),
        singlets=states,
        triplet=t,
        E_triplet_minus_S0_Eh=t['energy_Eh'] - roots[0]['energy_Eh'],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    value = calculate(args.work)
    with args.out.open('x') as stream:
        print(json.dumps(value, indent=2, allow_nan=False), file=stream)
