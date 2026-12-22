"""Fixed-reference Cartesian acceptance for the real physical graph response."""
import os
import platform

import numpy as np
import pyscf
import scipy

from analytic import compare_df, sa_refs
from verify import require, state_check


OPTIONS = dict(order='balanced', s=100.0, eta=1.0e-6)
DF_RADIUS = 3.023561800732525


def reference(case, delta=None):
    if case != 'df_lih':
        return sa_refs.reference(case, delta)
    return compare_df.reference(DF_RADIUS + (0.0 if delta is None else delta[1, 2]))


def environment():
    names = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pyscf=pyscf.__version__,
        threads={n: os.getenv(n) for n in names},
    )


def vectors(a, b):
    """Do not count symmetry copies or a conventional zero diagonal NAC."""
    require(a.shape == b.shape and a.shape[-1] == 3, 'incompatible Cartesian arrays')
    x, y = (v.reshape(-1, 3) for v in (a, b))
    require(np.isfinite(x).all() and np.isfinite(y).all(), 'non-finite physical quantity')
    scale = np.maximum(np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1))
    error = np.linalg.norm(x - y, axis=1)
    relative = 1.0e-12 * scale
    limit = np.maximum(1.0e-12, relative)
    return dict(
        checked=len(error),
        failed=int(np.sum(error > limit)),
        abs_fallback=int(np.sum((error > relative) & (error <= limit))),
        max_error=float(error.max(initial=0.0)),
        max_fraction=float((error / limit).max(initial=0.0)),
    )


def compare(actual, expected, degenerate=False):
    """Count gradients, off-diagonal numerators and off-diagonal NAC separately."""
    result = state_check(actual['energies'], expected['energies'])
    i, j = np.triu_indices(len(actual['energies']), 1)
    for a in (actual, expected):
        num, nac = a['numerator'], a['nac']
        require(
            np.isfinite(num).all() and np.array_equal(num, num.swapaxes(0, 1)), 'lost symmetric numerator'
        )
        if degenerate:
            require(
                len(i) == 1
                and np.isnan(a['gradients']).all()
                and np.isnan(nac[i, j]).all()
                and np.isnan(nac[j, i]).all(),
                'expected degenerate pair with undefined slopes and NAC',
            )
        else:
            require(np.array_equal(nac, -nac.swapaxes(0, 1)), 'lost antisymmetry')
    if degenerate:
        include_diagonal = np.triu_indices(2)
        result['degenerate_block'] = vectors(
            *(a['numerator'][include_diagonal] for a in (actual, expected))
        )
    else:
        result['gradients'] = vectors(actual['gradients'], expected['gradients'])
        for k in ('numerator', 'nac'):
            result[k] = vectors(actual[k][i, j], expected[k][i, j])
    return result


def combine(rows):
    total = {}
    for group in rows:
        for key, item in group.items():
            target = total.setdefault(key, {})
            for name, value in item.items():
                old = target.get(name, 0)
                target[name] = max(old, value) if name.startswith('max_') else old + value
    return total
