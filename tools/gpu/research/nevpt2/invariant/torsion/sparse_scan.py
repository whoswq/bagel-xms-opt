"""Check a single cached sparse contraction plan across each seven-point molecular scan."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytic.adjoint.audit import combine
from cubic import Cubic
from cubic.device import audit
from verify import require


def measure(base, library, repeat):
    points = []
    models = {}
    for name, folder in [('22', 'refs'), ('43', 'bigger'), ('44', 'larger')]:
        inputs = {}
        for a in range(0, 91, 15):
            with np.load(base / folder / f'{a:03d}/input.npz') as z:
                inputs[a] = dict(z)
        # Include setup separately. Plans contain only incidence data and no amplitudes.
        dense = Cubic(inputs[0])
        sparse = Cubic(inputs[0], sparse_library=library)
        plans = {'dense': dense.plan, 'sparse': sparse.plan}
        row = dict(
            first_s=dict(dense=dense.timings, sparse=sparse.timings),
            external_determinants=len(dense.x),
            dense_products=dense.plan.products,
            sparse_products=sparse.plan.sparse.products,
        )
        for a, data in inputs.items():
            d = Cubic(data, plan=dense.plan)
            s = Cubic(data, plan=sparse.plan)
            err = audit(d, s)
            matrices = [err[k] for k in ('image', 'third', 'heff')]
            op = dict(
                checked=len(matrices),
                failed=sum(v['failed'] for v in matrices),
                abs_fallback=sum(v['abs_fallback'] for v in matrices),
                max_error=max(v['error'] for v in matrices),
            )
            points.append(
                dict(
                    angle_deg=a,
                    model=name,
                    energies_Eh=s.energies.tolist(),
                    checks=dict(states=err['states'], gaps=err['gaps'], operator=op),
                )
            )
        times = {k: [] for k in plans}
        for j in range(repeat):
            for key in list(plans)[:: 1 if j % 2 == 0 else -1]:
                start = perf_counter()
                for data in inputs.values():
                    Cubic(data, plan=plans[key])
                times[key].append(perf_counter() - start)
        row.update(scan_s=times, median_s={k: float(np.median(t)) for k, t in times.items()})
        models[name] = row
        print(name, row['median_s'], flush=True)
    checks = combine(p['checks'] for p in points)
    print(checks)
    return dict(
        checks=checks,
        models=models,
        points=points,
        numpy=np.__version__,
        python=platform.python_version(),
        threads=1,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('library', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--repeat', type=int, default=3)
    a = p.parse_args()
    require(
        a.repeat > 0 and all(os.getenv(k + '_NUM_THREADS') == '1' for k in ('OMP', 'MKL', 'OPENBLAS')),
        'set OMP, MKL and OPENBLAS to one thread and repeat at least once',
    )
    with a.out.open('x') as f:
        print(json.dumps(measure(a.base, a.library, a.repeat), indent=2, allow_nan=False), file=f)
