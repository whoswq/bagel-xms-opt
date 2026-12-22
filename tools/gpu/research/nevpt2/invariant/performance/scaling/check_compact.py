"""Verify the wide-block reduction against unreduced augmented QR and rotations."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import accelerated
import verify
from scalar import krylov
from paired import audit


def check():
    rng = np.random.default_rng(41)
    cases = {}
    for dtype in ('real', 'complex'):
        def array(*shape):
            x = rng.normal(size=shape)
            return x if dtype == 'real' else x + 1j*rng.normal(size=shape)

        for mode in ('full', 'dependent', 'zero', 'degenerate', 'resonance'):
            order, m, r, nf = 3, 3, 5, 9
            e = np.array([-0.41, -0.37, 0.02])
            if mode == 'degenerate':
                e.fill(-0.3)
            t = array(r, r)
            d = 0.1*(t + t.conj().T)
            b = 0.01 * array(r, m*nf)
            off = rng.uniform(0.3, 1.2, nf)
            if mode in ('dependent', 'zero'):
                b[1:] = 0
                d = np.diag(np.diag(d))
                if mode == 'zero':
                    b[:] = 0
            if mode == 'resonance':
                off[0] = e[0] - np.linalg.eigvalsh(d)[0]
            src = b, [(slice(None), d)], np.zeros(1), off
            for eta in (1.e-6, 0.1):
                args = (src, e, order, eta, 100.)
                exact = krylov._project(*args)
                got = krylov._compact_project(*args)
                verify.require(got[2]['columns'] == m*r, 'unreduced test')
                cases[f'{dtype}_{mode}_{eta}'] = [verify.compare(x, y)
                                                  for x, y in zip(got[:2], exact[:2])]

    for df in (True, False):
        data = verify.fixture(p=1, a=2, nv=5, occ=(1, 1), roots=3, df=df)
        u = verify.unitary(3, 718)
        original = accelerated.solve(**data, compact=False)
        fast = accelerated.solve(**data)
        rotated = accelerated.solve(**verify.rotate(data, u))
        verify.require(any('original_columns' in p for p in fast['profile'].values()), 'no compact path')
        comparison = audit(original, fast)
        verify.require(not any(v['failed'] for v in comparison.values()), comparison)
        comparison['rotation'] = verify.compare(rotated['heff'], u.conj().T @ fast['heff'] @ u)
        cases['df' if df else 'four_index'] = comparison
    return cases


if __name__ == '__main__':
    print(json.dumps(check(), indent=2, allow_nan=False))
