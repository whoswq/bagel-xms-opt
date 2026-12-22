"""Paired CPU / one-GPU checks at fixed references. Does not perform CI searches."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pyscf
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'benzene')]
import dyall
from device_check import audit, summarize
from ethylene import twist
from benzene import seam
from h2 import rhf
import verify as v


def inputs():
    pole = json.loads((ROOT/'proof/h2.json').read_text())
    yield 'H2', rhf(pole['zero_bohr'])[2], ('full', 'shared', 'polynomial')
    yield 'complex', v.rotate(v.fixture(df=True), v.unitary(2, 721)), ('polynomial',)
    center = json.loads((ROOT/'ethylene/cpu.json').read_text())['centers']['shared']
    mc = twist.casscf(twist.geometry(center['delta_rad']))
    yield 'ethylene', dyall.cas_input(mc), ('full', 'shared')
    reference = json.loads((ROOT/'benzene/results/seam-large.json').read_text())
    q = reference['crossings']['shared']['xy_bohr']
    xyz = seam.reference()
    mc0, _ = seam.anchor(xyz, reference['basis'])
    mc = seam.displaced(mc0, xyz+np.einsum('i,ijk->jk', q, reference['axes']))
    yield 'benzene', dyall.cas_input(mc), ('full', 'shared')


def measure(data, mode, repeats):
    def solve(device, inspect=False):
        return dyall.solve(**data, device=device, contraction=mode, inspect_resonance=inspect,
                           window=9. if mode == 'polynomial' else None)
    cpu = solve('cpu', True)
    gpu = solve('cuda', True)
    proof = audit(cpu, gpu)
    res = {k:v.compare(cpu['resonance'][k], gpu['resonance'][k])
           for k in ('gram', 'orbital_weights')}
    v.compare(cpu['heff'], solve('cpu')['heff'])
    out = dict(cpu=summarize(cpu), cuda=summarize(gpu), resonance=res, fixed_input=proof,
               first_inspection_s=[cpu['seconds'], gpu['seconds']],
               residual_norm_Eh=float(cpu['resonance']['norm']), samples={k:[] for k in ('cpu','cuda')})
    for i in range(repeats):
        for backend in (('cpu', 'cuda') if i%2 == 0 else ('cuda', 'cpu')):
            raw = solve(backend)
            audit(cpu, raw)
            out['samples'][backend].append(raw['seconds'])
    out['median_s'] = {k:float(np.median(x)) for k,x in out['samples'].items()}
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    v.require(args.repeat >= 1, 'invalid repeat count')
    import cupy as cp
    v.require(cp.cuda.runtime.getDeviceCount() == 1, 'expose one GPU')
    result = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                  pyscf=pyscf.__version__, cupy=cp.__version__, cuda=cp.cuda.runtime.runtimeGetVersion(),
                  gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), devices=1,
                  s=100., eta=1.e-4, polynomial_window_Eh=9., kernel_tol=1.e-12,
                  threads={k:os.getenv(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},
                  cases={})
    for key, data, methods in inputs():
        result['cases'][key] = cases = {}
        for method in methods:
            cases[method] = row = measure(data, method, args.repeat)
            print(key, method, row['median_s'], row['fixed_input']['gaps'], flush=True)
    with args.output.open('x') as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
