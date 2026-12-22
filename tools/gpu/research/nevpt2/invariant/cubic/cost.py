"""Same archived ethylene orbitals. Time both energy solvers and the dense export separately."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / 'xms/intersections')]
import compare as c
from cubic import Cubic
from verify import state_check, compare, require


def run(center, probe, out, library):
    out.mkdir()
    for f in ('reference.json', 'ref.archive', 'smith.json', '631gd.json'):
        shutil.copy2(center / f, out / f)
    job = json.loads((out / 'reference.json').read_text())
    expected = json.loads((center / 'point.json').read_text())
    require(expected['gaps_Eh']['cubic'] < 1.0e-8, 'expected the final cubic zero')
    log = c.execute(out, 'export', probe, 'ref', 'export')
    data, _, checks = c.reconstruct(out, job['bagel'][2])
    result = dict(
        cpu=next(
            line.split(':')[-1].strip()
            for line in Path('/proc/cpuinfo').read_text().splitlines()
            if line.startswith('model name')
        ),
        python=platform.python_version(),
        numpy=np.__version__,
        threads={
            k: os.environ[k]
            for k in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BAGEL_NUM_THREADS')
        },
        cores=sorted(os.sched_getaffinity(0)),
        q_rad=expected['q_rad'],
        export_s=checks['transform_s'],
        samples=[],
    )
    plan = None
    for iteration in range(4):
        row = {}
        for method in ('xms', 'cubic') if iteration % 2 == 0 else ('cubic', 'xms'):
            if method == 'cubic':
                t = perf_counter()
                m = Cubic(data, plan=plan, max_mib=6144, sparse_library=library if plan is None else None)
                dt = perf_counter() - t
                plan = m.plan
                e = m.energies
                row['cubic_s'] = dt
                row['phases'] = m.timings
                if iteration:
                    row['action_check'] = compare(m.image, image)
                else:
                    image = m.image
                    result.update(
                        next_det=len(m.x),
                        products_per_root=plan.products,
                        dense_products_per_root=plan.dense_products,
                    )
            else:
                log = c.execute(out, f'xms{iteration}', probe, 'ref', 'smith.json')
                e, row['xms_diagnostics'] = c.xms(log, 3)
                row['xms_s'] = float(c.field(log, 'XMS_TIME')[0])
            row[method + '_check'] = state_check(e, expected['energies_Eh'][method])
        result['samples'].append(row)
    if plan.sparse:
        result.update(sparse_products_per_root=plan.sparse.products)
    result['medians_s'] = {k: np.median([r[k] for r in result['samples'][1:]]) for k in ('cubic_s', 'xms_s')}
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('center', 'probe', 'out'):
        p.add_argument(arg, type=lambda s: Path(s).resolve())
    p.add_argument('--sparse-library', type=Path)
    a = p.parse_args()
    data = run(a.center, a.probe, a.out, a.sparse_library)
    print(data['medians_s'])
    with (a.out / 'cost.json').open('x') as f:
        print(json.dumps(data, allow_nan=False, indent=2), file=f)
