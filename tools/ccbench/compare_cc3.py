"""Compare matched, separate-process CC3 and CCSD(T) benchmark directories."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from .__main__ import valid


def read(path):
    return json.loads(path.read_text())


def load_samples(root, method):
    plan = read(root/'plan.json')
    if plan['batch'] or plan['tiled'] or plan['ccsd_only'] or plan.pop('cc3') != (method == 'cc3'):
        raise ValueError(f'Expected individual dense {method} processes in {root}')
    env = read(root/'environment.json')
    machine = {k: env[k] for k in ('platform', 'affinity', 'gpu', 'builds')}
    if any(mode != 'cpu' for mode in plan['backend']) and not machine['gpu']:
        raise ValueError(f'Missing device identity in {root}')
    runs = {}
    for row in read(root/'report.json')['runs']:
        key = row['case'], row['requested'], row['sample']
        if key in runs:
            raise ValueError(f'Duplicate sample {key}')
        if (row['execution'] != 'completed' or not row['convergence'] or not valid(row)
                or row['method'] != method or not 0 < row['timing']['wall_s'] < float('inf')):
            raise ValueError(f'Unusable {method} sample {key}')
        case, mode, index = key
        spec = read(root/mode/f'{case}-{index}'/'input.json')
        if spec['bagel'][2].pop('title') != method:
            raise ValueError(f'Unexpected method in input {key}')
        runs[key] = (row, spec)
    return plan, machine, runs


def paired(cc3, baseline):
    """Check every repeat first. Report ratios of whole-process medians."""
    a, env_a, x = load_samples(cc3, 'cc3')
    b, env_b, y = load_samples(baseline, 'ccsd(t)')
    if a != b or env_a != env_b:
        raise ValueError('Different plans, CPU affinity, GPU or builds')
    rows = []
    for case in a['cases']:
        for mode in a['backend']:
            times, control, diff = [], [], []
            for i in range(1, a['repeat']+1):
                key = case, mode, i
                if key not in x or key not in y:
                    raise ValueError(f'Missing sample {key}')
                (p, first), (q, second) = x[key], y[key]
                same = ('o', 'v', 'naux', 'thread_settings', 'actual', 'triples', 'precision')
                if first != second or any(p[k] != q[k] for k in same):
                    raise ValueError(f'Different inputs or backends for {key}')
                ep, eq = p['energies'], q['energies']
                if not abs(ep['hf']-eq['hf']) <= 1.e-9 or not isfinite(ep['total']-eq['total']):
                    raise ValueError(f'Inconsistent reference or energies for {key}')
                diff.append(ep['total']-eq['total'])
                times.append(p['timing']['wall_s'])
                control.append(q['timing']['wall_s'])
            rows.append(dict(case=case, backend=mode, samples=len(times),
                             cc3_wall_s=median(times), ccsd_t_wall_s=median(control),
                             wall_ratio=median(times)/median(control), cc3_minus_ccsd_t_eh=median(diff)))
    if sum(r['samples'] for r in rows) != len(x) or len(x) != len(y):
        raise ValueError('Unexpected extra samples')
    return dict(accepted=False, pairs=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cc3', type=Path)
    parser.add_argument('ccsd_t', type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(paired(args.cc3, args.ccsd_t), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
