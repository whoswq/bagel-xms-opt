"""Full-space LiH control on exactly the DF Hamiltonian used by benchmark.py."""

import json
from pathlib import Path
import sys

import numpy as np
from pyscf import fci

from benchmark import require, save


def control(folder):
    report = json.loads((folder / 'results.json').read_text())
    with np.load(folder / 'input.npz', allow_pickle=False) as data:
        h, g, enuc = data['h'], data['eri'], float(data['enuc'])
        occ = tuple(data['nelec'] + data['nclosed'])
        model = data['ci']
    n = len(h)
    require(report['case'] == 'lih' and n == 19 and occ == (2, 2) and model.shape == (4, 2),
            'this control is for four-electron LiH only')
    solver = fci.direct_spin0.FCISolver()
    solver.conv_tol_residual = 1.e-10
    # Include the next two singlets to resolve the separation from the model pair.
    e, roots = solver.kernel(h, g, n, occ, ecore=enuc, nroots=4, tol=1.e-14,
                             lindep=1.e-22, max_cycle=200, max_space=64)
    require(np.all(solver.converged) and e[2] > e[1] > e[0], 'incomplete LiH singlet spectrum')
    h2e = fci.direct_spin1.absorb_h1e(h, g, n, occ, .5)
    residuals, spin = [], []
    for energy, c in zip(e, roots):
        hc = fci.direct_spin1.contract_2e(h2e, c, n, occ)
        residuals.append(float(np.linalg.norm(hc - (energy-enuc)*c)))
        spin.append(float(fci.spin_op.spin_square0(c, n, occ)[0]))
    require(max(residuals) < 1.e-10 and max(map(abs, spin)) < 1.e-10, 'FCI residual or spin failure')
    # The first orbital is doubly occupied in the CAS. Each spin has one
    # electron in orbital 1 or 2 and none in the external space (zero based).
    addr = [fci.cistring.str2addr(n, 2, 1 | (1 << i)) for i in (1, 2)]
    restricted = np.column_stack([v[np.ix_(addr, addr)].ravel() for v in roots[:2]])
    weights = np.abs(model.T @ restricted)**2
    require(np.all(np.diag(weights) > .5), 'unexpected mapping between CAS and FCI roots')
    gap = float(e[1]-e[0])
    out = dict(fci_Eh=e.tolist(), gap_Eh=gap, residuals=residuals, spin_square=spin,
               cas_fci_overlap_squared=weights.tolist())
    for name in ('xms', 'dyall'):
        pt = report['samples'][0][name]
        out[name] = dict(error_Eh=(np.array(pt['energies_Eh'])-e[:2]).tolist(),
                         gap_error_Eh=pt['gap_Eh']-gap)
    save(folder / 'fci.json', out)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: python lih_fci.py BENCHMARK_DIR/lih')
    control(Path(sys.argv[1]))
