"""Alternate fresh Python processes for the full Cartesian response."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter


def worker(case, mode):
    from analytic import adjoint, pt
    from analytic.adjoint.audit import OPTIONS, reference

    start = perf_counter()
    mc = reference(case)
    t = perf_counter()
    engine = adjoint if mode == 'reverse' else pt
    result = engine.nuclear(mc, **OPTIONS)
    end = perf_counter()
    payload = {k: result[k].tolist() for k in ('energies', 'gradients', 'numerator', 'nac')}
    print(json.dumps(dict(reference_s=t - start, response_s=end - t, values=payload), allow_nan=False))


def measure(cases, repeat):
    import numpy as np
    from analytic.adjoint.audit import combine, compare, environment, OPTIONS

    modes = ('forward', 'reverse')
    results = {}
    for case in cases:
        items = {mode: [] for mode in modes}
        audits = []
        for i in range(repeat):
            values = {}
            for mode in modes if i % 2 == 0 else reversed(modes):
                t = perf_counter()
                payload = subprocess.check_output(
                    [sys.executable, '-B', '-m', 'analytic.adjoint.timing', '--worker', case, mode],
                    text=True,
                )
                elapsed = perf_counter() - t
                rec = json.loads(payload)
                values[mode] = {k: np.asarray(a) for k, a in rec.pop('values').items()}
                items[mode].append(dict(**rec, process_s=elapsed))
            audits.append(compare(values['reverse'], values['forward']))
        medians = {key: {k: median(r[k] for r in rows) for k in rows[0]} for key, rows in items.items()}
        results[case] = dict(medians=medians, samples=items, checks=combine(audits))
    return dict(
        environment=environment(),
        options=OPTIONS,
        repeat=repeat,
        cases=results,
        checks=combine(r['checks'] for r in results.values()),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', nargs=2)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
    else:
        if args.repeat <= 0:
            parser.error('repeat must be positive')
        record = measure(('df_lih', 'water', 'ethylene'), args.repeat)
        text = json.dumps(record, indent=2, allow_nan=False)
        if args.output:
            with args.output.open('x') as stream:
                print(text, file=stream)
        else:
            print(text)
        if any(c['failed'] for c in record['checks'].values()):
            raise SystemExit(1)
