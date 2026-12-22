"""Repeated fixed-input CPU/single-CUDA checks. Timings exclude AO-to-MO preparation."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pyscf
from pyscf import fci, gto, mcscf, scf

import dyall
from verify import compare, require, state_check


def df_reference():
    """A larger virtual space with no four-index molecular ERI export."""
    mol = gto.M(atom='O 0 0 1.210;C 0 0 0;H 0 .936 -.584;H 0 -.936 -.584',
                basis='cc-pvtz', unit='Angstrom', verbose=0)
    aux = 'cc-pvtz-jkfit'
    mf = scf.RHF(mol).density_fit(auxbasis=aux).run(conv_tol=1.e-11)
    mc = mcscf.CASSCF(mf, 6, 6).density_fit(auxbasis=aux)
    mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.fcisolver.conv_tol = 1.e-13
    mc.max_cycle_macro = 120
    mc.state_average_([.5, .5])
    mc.kernel()
    require(mf.converged and mc.converged, 'DF-CASSCF reference failed')
    h1, ec = mc.get_h1eff()
    solver = fci.direct_spin0.FCISolver(mol)
    e, roots = solver.kernel(h1, mc.get_h2eff(), 6, (3, 3), ecore=ec,
                             nroots=2, tol=1.e-16, max_cycle=120)
    require(np.all(solver.converged), 'final CI failed')
    state_check(e, np.asarray(mc.e_states))
    return dict(dyall.cas_input(mc, roots), cas_energies=e)


def summarize(row):
    return dict(energies_Eh=row['energies'].tolist(), gap_Eh=float(np.diff(row['energies'])[0]),
                residual_Eh=float(row['residual']), amplitude_norm=row['amplitude_norm'],
                largest_external_block=row['largest_external_block'],
                damped_fraction=row['damped_fraction'], tiles=row['tiles'], fused=row['fused_tiles'])


def audit(a, b):
    require(a['sectors'].keys() == b['sectors'].keys(), 'different sector coverage')
    errors = {k: compare(a[k], b[k]) for k in ['h0', 'heff', 'delta']}
    for key, matrix in a['sectors'].items():
        errors[key] = compare(matrix, b['sectors'][key])
        errors['diagnostics_'+key] = compare(a['diagnostics'][key], b['diagnostics'][key])
    return dict(**state_check(a['energies'], b['energies']), operators=errors,
                operator_failed=sum(v['failed'] for v in errors.values()),
                operator_abs_fallback=sum(v['abs_fallback'] for v in errors.values()))


def benchmark(inputs, repeat, max_dim, contraction):
    archived = inputs.pop('cas_energies')
    inputs['contraction'] = contraction
    result = dict(nmo=len(inputs['h']), nact=int(inputs['nact']), nclosed=int(inputs['nclosed']),
                  eri_shape=inputs['eri'].shape, archived_cas_Eh=archived.tolist())
    refs = {}
    for device in ['cpu', 'cuda']:
        raw = dyall.solve(**inputs, device=device, max_dim=max_dim)
        refs[device] = raw
        result[device] = dict(**summarize(raw), first_s=raw['seconds'], repeated_s=[],
                              model=state_check(np.linalg.eigvalsh(raw['h0']), archived))
    result['fixed_input'] = audit(refs['cpu'], refs['cuda'])
    require(refs['cuda']['fused_tiles'] > 0, 'GPU pair fusion not exercised')
    unfused = dyall.solve(**inputs, device='cuda', max_dim=max_dim, fused=False)
    result['generic_cuda'] = dict(**summarize(unfused), fixed_input=audit(refs['cpu'], unfused))
    for i in range(repeat):
        for device in (['cpu', 'cuda'] if i % 2 == 0 else ['cuda', 'cpu']):
            row = dyall.solve(**inputs, device=device, max_dim=max_dim)
            audit(refs['cpu'], row)
            result[device]['repeated_s'].append(row['seconds'])
    for device in refs:
        result[device]['median_s'] = float(np.median(result[device]['repeated_s']))
    result['cpu_over_cuda'] = result['cpu']['median_s']/result['cuda']['median_s']
    result['s_scan'] = {s: summarize(dyall.solve(**inputs, device='cuda', max_dim=max_dim, s=s))
                        for s in (25., 100., 400.)}
    if contraction == 'shared':
        result['eta_scan'] = {eta: summarize(dyall.solve(**inputs, device='cuda',
                                           max_dim=max_dim, eta=eta)) for eta in (1.e-3, 1.e-5)}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='*', help='xms/<case>/input.npz')
    parser.add_argument('--df', action='store_true', help='also run DF H2CO/cc-pVTZ')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--max-dim', type=int, default=2500)
    parser.add_argument('--contraction', choices=('full', 'shared'), default='full')
    args = parser.parse_args()
    require(args.repeat > 0 and (args.paths or args.df), 'missing repeats or inputs')
    report = dict(numpy=np.__version__, pyscf=pyscf.__version__, python=sys.version.split()[0],
                  threads={k: os.getenv(k) for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                       'MKL_NUM_THREADS']}, max_dim=args.max_dim,
                  s=100., samples=args.repeat, cases={}, contraction=args.contraction,
                  eta=1.e-4 if args.contraction == 'shared' else None)
    for path in args.paths + ([None] if args.df else []):
        key = path.parent.name if path else 'h2co_df_tz'
        require(key not in report['cases'], 'repeated case identifier')
        if path:
            with np.load(path, allow_pickle=False) as data:
                inputs = dict(data)
        else:
            inputs = df_reference()
        report['cases'][key] = row = benchmark(inputs, args.repeat, args.max_dim, args.contraction)
        print(key, 'CPU, GPU (s)', row['cpu']['median_s'], row['cuda']['median_s'],
              row['fixed_input']['gaps'], flush=True)
    import cupy as cp
    report.update(cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                  gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                  devices=cp.cuda.runtime.getDeviceCount())
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
