"""Fixed-archive comparisons. Keep cold starts separate from repeated PT solves."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pyscf
import scipy

import accelerated
import dyall
from scalar import krylov
from verify import state_check, require


def audit(a, b):
    errors = {}
    for group in ('sectors', 'diagnostics', 'model'):
        x, y = (z[group] if group != 'model' else {k: z[k] for k in ('h0', 'delta', 'heff')} for z in [a, b])
        require(x.keys() == y.keys(), 'incomplete groups')
        fails, small, diff = [], [], {}
        for k in x:
            err = float(np.linalg.norm(x[k] - y[k]))
            scale = max(np.linalg.norm(x[k]), np.linalg.norm(y[k]))
            if not np.isfinite(err) or err > 1.0e-12 * max(1.0, scale):
                fails.append(k)
            elif err > 1.0e-12 * scale:
                small.append(k)
            diff[k] = err
        errors[group] = dict(checked=len(x), failed=fails, abs_fallback=small, errors=diff)
    return dict(**state_check(a['energies'], b['energies']), **errors)


def measure(p, devices, repeat, order, compare, reference, limit):
    with np.load(p / 'input.npz') as d:
        data = dict(d)
    archive = data.pop('cas_energies')
    row = dict(cas_Eh=archive.tolist(), nact=int(data['nact']), nmo=len(data['h']))
    opts = dict(**data, order=order, eta=1.0e-6, max_dim=limit)
    initial = {}
    calls = {d: lambda device=d: accelerated.solve(**opts, device=device) for d in devices}
    if compare:
        calls['moments'] = lambda: krylov.solve(**opts, backend='moments')
    if reference:
        calls['full'] = lambda: dyall.solve(**data, max_dim=limit)
    for name, run in calls.items():
        x = initial[name] = run()
        e = x['energies']
        row[name] = dict(
            first_s=x['seconds'],
            energies_Eh=e.tolist(),
            gap_Eh=float(e[1] - e[0]),
            reference=state_check(np.linalg.eigvalsh(x['h0']), archive),
            abs_h01_Eh=float(abs(x['heff'][0, 1])),
            cas_residual_Eh=float(x['residual']),
            spin_pair=x.get('spin_pair'),
            ladder_residual=x.get('ladder_residual'),
            damped_fraction=float(x['damped_fraction']),
            amplitude_norm=float(x['amplitude_norm']),
            profile=x.get('profile'),
            samples_s=[],
            preparation_s=[],
            timings={},
        )
        if name == 'full':
            approx = initial[devices[0]]
            row[name]['error_contracted_Eh'] = (approx['energies'] - e).tolist()
            row[name]['sector_differences_Eh'] = {
                key: float(np.linalg.norm(val - x['sectors'][key])) for key, val in approx['sectors'].items()
            }
        else:
            row[name]['audit'] = audit(initial[devices[0]], x)
    methods = [d for d in calls if d != 'full']
    for j in range(repeat):
        for name in methods if j % 2 == 0 else list(reversed(methods)):
            x = calls[name]()
            state_check(x['energies'], initial[name]['energies'])
            for section, record in audit(initial[devices[0]], x).items():
                require(not record['failed'], f'{p.name} {name} {section}: {record}')
            cell = row[name]
            cell['samples_s'].append(x['seconds'])
            cell['preparation_s'].append(x['prepare_s'])
            for k, l in x['profile'].items():
                cell['timings'].setdefault(k, []).append(l.get('seconds', l.get('total_s')))
    for name in methods:
        row[name]['median_s'] = float(np.median(row[name]['samples_s']))
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--cases', nargs='+', default=['lih', 'water', 'h2co', 'h2co8'])
    p.add_argument('--devices', nargs='+', default=['cpu'], choices=['cpu', 'cuda'])
    p.add_argument('--repeat', type=int, default=5)
    p.add_argument('--order', default='balanced')
    p.add_argument('--moments', action='store_true')
    p.add_argument('--full', action='store_true', help='also diagonalize the full active blocks once')
    p.add_argument('--max-dim', type=int, default=5000)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    require(args.repeat > 0, 'missing repeats')
    order = args.order if args.order in ('balanced', 'extended') else int(args.order)
    report = dict(
        order=order,
        s=100.0,
        eta=1.0e-6,
        repeat=args.repeat,
        versions=[sys.version.split()[0], np.__version__, scipy.__version__, pyscf.__version__],
        threads={k: os.getenv(k) for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')},
        cases={},
    )
    if 'cuda' in args.devices:
        cp = dyall._array_module('cuda')
        report.update(
            cupy=cp.__version__,
            gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
            devices=cp.cuda.runtime.getDeviceCount(),
        )
    with args.output.open('x') as f:
        for case in args.cases:
            r = report['cases'][case] = measure(
                args.root / case, args.devices, args.repeat, order, args.moments, args.full, args.max_dim
            )
            for d in args.devices:
                print(
                    case,
                    d,
                    round(r[d]['median_s'], 6),
                    r[d]['energies_Eh'],
                    {k: t['failed'] for k, t in r[d]['audit'].items() if t['failed']},
                    flush=True,
                )
        print(json.dumps(report, indent=2, allow_nan=False), file=f)
