"""Independent dense Ms=0 diagonalization for all completed STO-3G cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import comb
from pathlib import Path

from prepare import MAIN, fci, np, require, save
from scipy.linalg import eigh


def point(args):
    panel, folder, row = args
    ref = row['reference']
    n = ref['nmo']
    occ = tuple(i + ref['nclosed'] for i in ref['nelec'])
    m = comb(n, occ[0])
    require(occ[0] == occ[1] and m * m <= 3200, 'dense dimension')
    with np.load(folder / 'input.npz') as z:
        h, g, en = z['h'], z['eri'], float(z['enuc'])
    addr, matrix = fci.direct_spin1.pspace(h, g, n, occ, np=m * m)
    require(np.array_equal(np.sort(addr), np.arange(m * m)), 'incomplete determinant space')
    energies, coeff = eigh(matrix, subset_by_index=[0, min(m * m - 1, 23)], driver='evr')
    target = row['fci_runs']['diagonal']['energies_Eh']
    states = []
    spins = []
    residuals = []
    for i, (w, v) in enumerate(zip(energies, coeff.T)):
        ci = np.empty(m * m)
        ci[addr] = v
        s2 = float(fci.spin_op.spin_square0(ci.reshape(m, m), n, occ)[0])
        spins.append(s2)
        if abs(s2) < 1.0e-9:
            states.append(i)
            residuals.append(float(np.linalg.norm(matrix @ v - w * v)))
            if len(states) == 3:
                break
    require(len(states) == 3 and max(residuals) < 1.0e-9, 'singlet spectrum')
    roots = energies[states] + en
    delta = roots - target
    result = dict(
        key=row['key'],
        panel=panel,
        dimension=m * m,
        indices=states,
        spin_squared=spins,
        energies_Eh=roots.tolist(),
        residuals_Eh=residuals,
        max_error_Eh=float(max(np.max(np.abs(delta)), np.ptp(delta))),
    )
    require(result['max_error_Eh'] < 1.0e-9, 'Davidson/dense comparison')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--supplemental', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    tasks = []
    for panel in ['primary', 'control', 'water43', 'water44', 'tracked']:
        primary = panel == 'primary'
        path = a.raw if primary else a.supplemental / (panel + '.json')
        folder = a.cases if primary else a.supplemental / panel
        for x in json.loads(path.read_text())['points']:
            if (primary and x['species'] in MAIN) or x['failures']:
                continue
            tasks.append((panel, folder / x['key'], x))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(point, tasks))
    print('dense checks', len(rows), 'max spectrum error (Eh)', max(x['max_error_Eh'] for x in rows))
    save(a.output, dict(points=rows))
