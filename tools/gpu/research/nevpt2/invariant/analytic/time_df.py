"""Three independent DF LiH analytic gradient and derivative-coupling processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from statistics import median


def worker():
    from compare_df import reference, ROOT, pt

    r = json.loads((ROOT / 'analytic/compare_df.json').read_text())
    start = perf_counter()
    mc = reference(r['bohr'])
    t = perf_counter()
    x = pt.nuclear(mc, order='balanced', eta=1.0e-6)
    stop = perf_counter()
    q = r['methods']['balanced']
    import numpy as np

    if (
        np.linalg.norm(x['energies'] - q['energies_Eh']) > 1.0e-9
        or np.linalg.norm(x['gradients'] - q['gradient_Eh_per_bohr']) > 1.0e-8
        or np.linalg.norm(abs(x['nac'][0, 1]) - np.abs(q['d01_per_bohr'])) > 1.0e-8
    ):
        raise RuntimeError('inconsistent analytical results')
    print(
        json.dumps(
            dict(
                reference_s=t - start,
                analytical_s=stop - t,
                elapsed_s=stop - start,
                gradient_H_z=x['gradients'][:, 1, 2].tolist(),
                abs_d01_H_z=abs(x['nac'][0, 1, 1, 2]),
            )
        )
    )


def run():
    samples = []
    for _ in range(3):
        t = perf_counter()
        output = subprocess.check_output([sys.executable, '-B', __file__, '--worker'], text=True)
        samples.append(dict(process_s=perf_counter() - t, **json.loads(output)))
    return dict(
        threads={k: os.getenv(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
        samples=samples,
        median_s={k: median(x[k] for x in samples) for k in samples[0] if k.endswith('_s')},
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker()
    else:
        report = run()
        with args.output.open('x') as f:
            print(json.dumps(report, indent=2, allow_nan=False), file=f)
