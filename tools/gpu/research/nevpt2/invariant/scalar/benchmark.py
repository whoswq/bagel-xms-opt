"""Fixed-reference CPU timings and contraction errors with interleaved methods."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pyscf
import scipy

import krylov
import dyall
import verify
from validate import h3_pair, controls, PARAMS, error, require
from proof import device


def cases():
    a, b, sg, tr = h3_pair()
    yield 'H3', a
    yield 'H3_pair_singlet', sg
    yield 'H3_pair_triplet', tr
    yield 'LiH', controls.monomer(1.6)
    for name, data, _ in device.inputs():
        if name in ('H2', 'ethylene', 'benzene'):
            yield name, data


def solve(data, method):
    if method in ('full', 'shared'):
        return dyall.solve(**data, contraction=method, device='cpu')
    return krylov.solve(**data, **{**PARAMS, 'order': method})


def compare(x, y):
    a, b = x['energies'], y['energies']
    return dict(matrix_norm_Eh=error(x['heff'], y['heff']),
                energies_Eh=a.tolist(), shift_Eh=(a-b).tolist(),
                max_abs_state_Eh=float(np.max(abs(a-b))),
                max_abs_gap_Eh=float(np.max(abs(verify.gaps(a)-verify.gaps(b)), initial=0.)),
                sectors_Eh={k: error(v, y['sectors'].get(k, 0)) for k, v in x['sectors'].items()})


def measure(data, repeat):
    methods = ['full', 'shared', 3, 'balanced']
    baseline = {kind: solve(data, kind) for kind in methods}
    items = {str(kind): dict(samples_ms=[], vs_full=compare(row, baseline['full']),
                             damped_fraction=row['damped_fraction'])
             for kind, row in baseline.items()}
    u = verify.unitary(data['ci'].shape[1], 702)
    rotated = solve(verify.rotate(data, u), 'balanced')
    r = baseline['balanced']
    cov = require(error(rotated['heff'], u.conj().T @ r['heff'] @ u))
    verify.state_check(rotated['energies'], r['energies'])
    # Always warm up once. Rotate the first method and reverse every other round.
    for j in range(repeat):
        ordered = methods[j % len(methods):]+methods[:j % len(methods)]
        for kind in ordered[::(-1 if j % 2 else 1)]:
            start = perf_counter()
            row = solve(data, kind)
            elapsed = perf_counter()-start
            require(error(row['heff'], baseline[kind]['heff']))
            item = items[str(kind)]
            item['samples_ms'].append(1000*elapsed)
            if kind == 'balanced':
                item.setdefault('prepare_ms', []).append(1000*row['prepare_s'])
                for label, values in row['profile'].items():
                    profile = item.setdefault('profile', {}).setdefault(label, {})
                    for name, value in values.items():
                        if name.endswith('_s'):
                            profile.setdefault(name[:-2]+'_ms', []).append(1000*value)
                        else:
                            profile[name] = value
    for item in items.values():
        item['median_ms'] = float(np.median(item['samples_ms']))
    for profile in items['balanced']['profile'].values():
        for k, val in list(profile.items()):
            if k.endswith('_ms'):
                profile[k] = float(np.median(val))
    return dict(orbitals=len(data['h']), nclosed=data['nclosed'], active=data['nact'],
                electrons=list(map(int, data['nelec'])), roots=len(r['heff']),
                model_residual_Eh=r['residual'], complex_rotation_Eh=cov,
                speedup_vs_full=items['full']['median_ms']/items['balanced']['median_ms'],
                speedup_vs_shared=items['shared']['median_ms']/items['balanced']['median_ms'],
                methods=items)


def run(repeats):
    env = {k: os.getenv(k) for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')}
    verify.require(set(env.values()) == {'1'}, 'run with all thread counts pinned to one')
    verify.require(repeats >= 1, 'invalid repeat count')
    cpu = platform.processor()
    if Path('/proc/cpuinfo').is_file():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                cpu = line.split(':', 1)[-1].strip()
                break
    out = dict(cpu=cpu, threads=env, versions=dict(python=platform.python_version(),
               numpy=np.__version__, scipy=scipy.__version__, pyscf=pyscf.__version__),
               settings=PARAMS, repeats=repeats, cases={})
    with contextlib.redirect_stdout(sys.stderr):
        for name, data in cases():
            out['cases'][name] = row = measure(data, repeats)
            print(name, {k: round(item['median_ms'], 3) for k, item in row['methods'].items()},
                  row['methods']['balanced']['vs_full']['matrix_norm_Eh'], flush=True)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--repeat', type=int, default=5)
    args = parser.parse_args()
    data = json.dumps(run(args.repeat), indent=2, allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(data)
    else:
        print(data, end='')
