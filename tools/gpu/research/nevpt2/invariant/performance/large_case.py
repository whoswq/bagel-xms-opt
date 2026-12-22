"""One fixed large CASCI input. Use --other for cross-device verification."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accelerated
from large import arrays, restore
from paired import audit
from verify import state_check, require


def measure(args):
    with np.load(args.source) as f:
        data = dict(f)
    reference = data.pop('cas_energies')
    opts = dict(
        device=args.device,
        order=args.order,
        eta=1.0e-6,
        s=100.0,
        max_dim=args.max_dim,
        max_mib=args.max_mib,
        spin_reduce=args.spin_reduce,
    )
    start = accelerated.solve(**data, **opts)
    result = dict(
        **opts,
        nclosed=int(data['nclosed']),
        nact=int(data['nact']),
        dim=len(data['ci']),
        threads={k: os.getenv(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
        reference_Eh=reference.tolist(),
        reference=state_check(np.linalg.eigvalsh(start['h0']), reference),
        first_s=start['seconds'],
        paired=start['spin_pair'],
        ladder=start['ladder_residual'],
        cas_residual_Eh=float(start['residual']),
        damped_fraction=start['damped_fraction'],
        amplitude_norm=start['amplitude_norm'],
        first=arrays(start),
        profile=start['profile'],
        timings_s=[],
        sector_times_s={}
    )
    for _ in range(args.repeat):
        x = accelerated.solve(**data, **opts)
        for field in audit(start, x).values():
            require(not field['failed'], 'repeat check')
        result['timings_s'].append(x['seconds'])
        for k, v in x['profile'].items():
            result['sector_times_s'].setdefault(k, []).append(v['seconds'])
    if args.repeat:
        result['median_s'] = float(np.median(result['timings_s']))
    if args.device == 'cuda':
        import cupy as cp

        result.update(
            cupy=cp.__version__,
            gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
            devices=cp.cuda.runtime.getDeviceCount(),
            pool_bytes_after=cp.get_default_memory_pool().total_bytes(),
        )
    if args.other:
        other = json.loads(args.other.read_text())
        require(other['order'] == args.order and other['device'] != args.device, 'unmatched cross-check')
        result['audit'] = audit(restore(other['first']), start)
        for field in result['audit'].values():
            require(not field['failed'], 'CPU/GPU check')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--order', choices=['balanced', 'extended'], default='balanced')
    p.add_argument('--max-dim', type=int, default=65000)
    p.add_argument('--max-mib', type=int, default=8192)
    p.add_argument('--spin-reduce', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--other', type=Path)
    args = p.parse_args()
    record = measure(args)
    print(record['first']['energies'], record['timings_s'], flush=True)
    with args.output.open('x') as f:
        print(json.dumps(record, indent=2, allow_nan=False), file=f)
