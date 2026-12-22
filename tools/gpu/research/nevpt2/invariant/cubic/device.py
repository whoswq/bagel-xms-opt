"""Single-GPU audit for the external V action. All reference and graph work stays on CPU."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy
import pyscf

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from analytic import sa_refs, sacasscf
from cubic import Cubic
from verify import compare, state_check, require


def prepare(src, out):
    out.mkdir()
    for case in ['LiH-2', 'H4-5', 'BeH2-3', 'H6-2', 'H2O-2', 'CH2-2', 'NH3-2']:
        with np.load(src / case / 'input.npz') as f:
            np.savez(out / (case + '.npz'), **dict(f))
    ref = sacasscf.prepare(sa_refs.reference('ethylene'))
    np.savez(out / 'ethylene.npz', **ref.data)


def audit(x, y):
    return dict(
        **state_check(x.energies, y.energies),
        heff=compare(x.heff, y.heff),
        third=compare(x.third, y.third),
        image=compare(x.image, y.image)
    )


def measure(source, repeat, max_mib, xp, library=None):
    with np.load(source) as f:
        data = dict(f)
    cpu = Cubic(data, max_mib=max_mib, sparse_library=library)
    gpu = Cubic(data, max_mib=max_mib, device='cuda-sparse' if library else 'cuda')
    result = dict(
        states=len(cpu.energies),
        energies_Eh=cpu.energies,
        nmo=len(data['h']),
        ext=len(cpu.x),
        incidences=cpu.plan.elements,
        products_per_root=cpu.plan.products,
        unpartitioned_products_per_root=cpu.plan.dense_products,
        cas_residual_Eh=cpu.residual,
        first=dict(cpu=cpu.timings, cuda=gpu.timings),
        samples=dict(cpu=[], cuda=[]),
        audit=audit(cpu, gpu),
    )
    if library:
        require(cpu.plan.sparse.products == gpu.plan.sparse.products, 'sparse work mismatch')
        result['sparse_products_per_root'] = cpu.plan.sparse.products
    for j in range(repeat):
        for name, plan in [('cpu', cpu.plan), ('cuda', gpu.plan)][:: 1 if j % 2 == 0 else -1]:
            start = perf_counter()
            x = Cubic(data, device=plan.device, plan=plan, max_mib=max_mib)
            wall = perf_counter() - start
            result['samples'][name].append(dict(**x.timings, wall_s=wall))
            audit(cpu, x)
    result['median'] = {
        k: {t: float(np.median([row[t] for row in v])) for t in v[0]} for k, v in result['samples'].items()
    }
    result['pool_bytes_after'] = xp.get_default_memory_pool().total_bytes()
    print(source.stem, result['median'], result['audit'], flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--max-mib', type=int, default=6144)
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--sparse-library', type=Path)
    args = p.parse_args()
    if args.prepare:
        prepare(args.path, args.out)
        sys.exit(0)
    import cupy as cp

    require(cp.cuda.runtime.getDeviceCount() == 1 and args.repeat > 0, 'one visible GPU, positive repeats')
    out = dict(
        repeat=args.repeat,
        max_mib=args.max_mib,
        devices=cp.cuda.runtime.getDeviceCount(),
        gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        cpu=next(
            (
                s.split(':')[-1].strip()
                for s in Path('/proc/cpuinfo').read_text().splitlines()
                if s.startswith('model name')
            ),
            None,
        ),
        threads={
            k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
        },
        versions=[
            sys.version.split()[0],
            np.__version__,
            scipy.__version__,
            pyscf.__version__,
            cp.__version__,
        ],
        cases={},
    )
    for path in sorted(args.path.glob('*.npz')):
        out['cases'][path.stem] = measure(path, args.repeat, args.max_mib, cp, args.sparse_library)
    require(len(out['cases']) == 8, 'incomplete cases')
    with args.out.open('x') as f:
        print(json.dumps(out, default=lambda x: x.tolist(), allow_nan=False, indent=2), file=f)
