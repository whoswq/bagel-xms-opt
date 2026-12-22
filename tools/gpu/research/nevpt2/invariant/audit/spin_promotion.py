"""Expose an even-spin state accepted by the Ms=0 spatial-exchange test in PySCF."""
from pathlib import Path
import sys

import numpy as np
from pyscf import fci

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dyall
import model


def initial():
    """Four electrons. Positive DF factors with large on-site and weaker exchange terms."""
    rng = np.random.default_rng(468)
    n = 4
    h = np.diag(np.arange(n)*.01)
    factors = []
    for i in range(n):
        for j in range(i+1):
            pair = np.zeros((n, n))
            pair[i, j] = pair[j, i] = 1. if i == j else .29+.03*rng.random()
            factors.append(pair)
    g = np.einsum('Lij,Lkl->ijkl', factors, factors)
    f = fci.direct_spin0.FCISolver()
    _, v = f.kernel(h[:3, :3], g[:3, :3, :3, :3], 3, (2, 2), nroots=1)
    assert abs(f.spin_square(v, 3, (2, 2))[0]) < 1.e-10
    return dict(h=h, eri=g, ci=v.reshape(-1, 1), nclosed=0, nact=3, nelec=(2, 2), enuc=0.)


def run():
    data = initial()
    solver = fci.direct_spin0.FCISolver()
    e, v = solver.kernel(data['h'], data['eri'], 4, (2, 2), nroots=3)
    s2 = [solver.spin_square(r, 4, (2, 2))[0] for r in v]
    print('PySCF direct_spin0 E, <S^2>', list(zip(e, s2)))
    result = dyall.solve(**data, device='cpu', inspect_resonance=True)
    expanded, _ = model.promote_singlets(data, result['resonance'], [3], 1)
    ci = expanded['ci'][:, 0].reshape(6, 6)
    value = solver.spin_square(ci, 4, (2, 2))[0]
    print('promote_singlets <S^2>', value)
    if abs(value) > 1.e-9:
        raise AssertionError('Promoted singlet has nonzero total spin')


if __name__ == '__main__':
    run()
