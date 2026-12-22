"""All-electron singlet full CI and independent displaced finite-basis NAC on the BAGEL DF inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import fci

from compare_df import inputs, require, ROOT


def solve(folder):
    data, _ = inputs(folder)
    n = len(data['h'])
    occ = tuple(data['nelec'] + data['nclosed'])
    require(n == 19 and occ == (2, 2), 'requires four-electron LiH in cc-pVDZ')
    h, g, enuc = data['h'], data['eri'], float(data['enuc'])
    solver = fci.direct_spin0.FCISolver()
    solver.conv_tol_residual = 1.0e-11
    e, c = solver.kernel(
        h, g, n, occ, nroots=3, tol=1.0e-14, ecore=enuc, lindep=1.0e-24, max_cycle=200, max_space=64
    )
    require(np.all(solver.converged) and min(np.diff(e)) > 1.0e-3, 'FCI spectrum')
    op = fci.direct_spin1.absorb_h1e(h, g, n, occ, 0.5)
    residuals = [
        float(np.linalg.norm(fci.direct_spin1.contract_2e(op, x, n, occ) - (w - enuc) * x))
        for w, x in zip(e, c)
    ]
    spin = [float(fci.spin_op.spin_square0(x, n, occ)[0]) for x in c]
    require(max(residuals) < 1.0e-10 and max(map(abs, spin)) < 1.0e-10, 'FCI residual or spin')
    return np.asarray(e[:2]), c[:2], dict(energies_Eh=e.tolist(), residuals=residuals, spin_squared=spin)


def run(work):
    e, c, central = solve(work / 'cases/lih')
    result = dict(central=central, points={}, differences=[])
    for step in (1000, 500):
        rows = []
        for sign in ('plus', 'minus'):
            label = sign + str(step)
            folder = work / 'diff' / label
            z, d, report = solve(folder)
            result['points'][label] = report
            overlap = np.load(folder / 'mo_overlap.npy')
            # Determinants contain two spatial orbitals of each spin.
            occ = np.asarray([(i, j) for j in range(1, 19) for i in range(j)])
            m = np.linalg.det(overlap[occ[:, None, :, None], occ[None, :, None, :]])
            link = np.array([[np.vdot(x, m @ y @ m.T) for y in d] for x in c])
            require(np.min(abs(link.diagonal())) > 0.99, 'lost singlet')
            link *= np.sign(link.diagonal())
            rows.append(np.r_[z, (link[0, 1] - link[1, 0]) * 0.5])
        slope = (rows[0] - rows[1]) / (2 * step * 1.0e-6)
        result['differences'].append(
            dict(step_bohr=step * 1.0e-6, gradient_H_z=slope[:2].tolist(), d01_H_z=float(slope[2]))
        )
    u, v = result['differences']
    g = (4 * np.array(v['gradient_H_z']) - u['gradient_H_z']) / 3
    nac = abs((4 * v['d01_H_z'] - u['d01_H_z']) / 3)
    result.update(gap_Eh=float(np.ptp(e)), gradient_H_z=g.tolist(), abs_d01_H_z=nac)
    cmp = json.loads((ROOT / 'analytic/compare_df.json').read_text())
    for key, model in [('xms', cmp['XMS']), ('balanced', cmp['methods']['balanced'])]:
        result[key] = dict(
            gap_error_Eh=float(np.ptp(model['energies_Eh']) - np.ptp(e)),
            energies_error_Eh=(np.asarray(model['energies_Eh']) - e).tolist(),
            gradient_error_H_z=(np.array(model['gradient_Eh_per_bohr'])[:, 1, 2] - g).tolist(),
            abs_d01_error_H_z=abs(model['d01_per_bohr'][1][2]) - nac,
        )
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = run(args.work)
    with args.output.open('x') as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
