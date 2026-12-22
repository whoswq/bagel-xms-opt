"""Run the shared contraction on a larger CAS with a fixed BAGEL reference."""
import argparse
import json
import os
from pathlib import Path
import resource

import numpy as np
import pyscf

import dyall
from device_check import audit, summarize
from verify import compare, require, state_check


def arrays(row):
    result = {k: row[k].tolist() for k in ('heff', 'h0', 'delta', 'energies')}
    for k in ('diagnostics', 'sectors'):
        result[k] = {key: val.tolist() for key, val in row[k].items()}
    return result


def restore(a):
    return {k: ({i: np.asarray(j) for i, j in v.items()} if isinstance(v, dict)
                else np.asarray(v)) for k, v in a.items()}


def run(args):
    with np.load(args.input, allow_pickle=False) as f:
        data = dict(f)
    e = data.pop('cas_energies')
    require(np.isrealobj(data['ci']), 'real columns needed')
    result = dict(device=args.device, python_threads={k: os.getenv(k) for k in
                  ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                  pyscf=pyscf.__version__, numpy=np.__version__, nmo=len(data['h']),
                  nact=int(data['nact']), nclosed=int(data['nclosed']), dim=len(data['ci']),
                  s=100., eta=1.e-4, contraction='shared', cas_Eh=e.tolist(),
                  max_dim=args.max_dim, repeated_s=[])
    ref = None
    for _ in range(args.repeat+1):
        row = dyall.solve(**data, device=args.device, max_dim=args.max_dim, contraction='shared')
        print(summarize(row), row['seconds'], flush=True)
        if ref is None:
            result.update(first_s=row['seconds'], first=summarize(row), tensors=arrays(row),
                          cas_check=state_check(np.linalg.eigvalsh(row['h0']), e))
            ref = row
        else:
            audit(ref, row)
            result['repeated_s'].append(row['seconds'])
    if args.cpu:
        cpu = json.loads(args.cpu.read_text())
        require(cpu['device'] == 'cpu' and cpu['dim'] == len(data['ci']), 'invalid CPU result')
        result['audit'] = audit(restore(cpu['tensors']), ref)
    if args.repeat:
        result['warm_median_s'] = float(np.median(result['repeated_s']))
    if args.rotate:
        q, _ = np.linalg.qr(np.random.default_rng(491).normal(size=(len(e), len(e))))
        rotated = dict(data, ci=data['ci'] @ q)
        test = dyall.solve(**rotated, device=args.device, max_dim=args.max_dim, contraction='shared')
        result['rotation'] = dict(**state_check(test['energies'], ref['energies']),
                                  heff=compare(test['heff'], q.T @ ref['heff'] @ q),
                                  sectors={k: compare(test['sectors'][k], q.T @ v @ q)
                                           for k, v in ref['sectors'].items()})
    result['process_rss_KiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if args.device == 'cuda':
        import cupy as cp
        result.update(cupy=cp.__version__, gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                      devices=cp.cuda.runtime.getDeviceCount(),
                      pool_bytes_after=cp.get_default_memory_pool().total_bytes())
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cpu', type=Path, help='CPU reference JSON for cross-device verification')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--repeat', type=int, default=0, help='warm calls after the initial solve')
    p.add_argument('--max-dim', type=int, default=65000)
    p.add_argument('--rotate', action='store_true', help='check a real orthogonal model rotation')
    args = p.parse_args()
    require(args.repeat >= 0, 'nonnegative repeat count required')
    report = run(args)
    with args.output.open('x') as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write('\n')
