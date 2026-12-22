"""Compare a ground-state CPU baseline with both CUDA restart and fused CUDA."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench
import pipeline
from bench import require, TOL
from pipeline import fields, one


def restart_job(cas, backend):
    args = SimpleNamespace(verify=False, tile=0, gpu_gram=True)
    job = bench.perturbation(cas, backend, 0, args)
    if backend == 'cuda':
        job['bagel'][-1]['nevpt2_opt']['ozaki'] = 'auto'
    return job


def methods(log, names):
    times = {name.lower(): float(one(log, rf'METHOD: {name}\s+(\S+)')) for name in names}
    require(all(0 <= t < math.inf for t in times.values()), 'invalid method times')
    return times


def cpu_preparation(folder, job, roots_log):
    log, wall = bench.read_log(folder, 'prepare')
    _, hf, _, cas, _ = job['bagel']
    roots = list(map(float, one(roots_log.read_text(), r'^ARCHIVE_ROOTS (.*)$').split()))
    require(len(roots) == cas['nstate'] and all(map(math.isfinite, roots)), 'invalid CPU roots')
    energy, err, it = one(log, r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)')
    require('CPU RHF compensated DF reference' in log and math.isfinite(float(energy)) and
            0 <= float(err) < hf['thresh'] and 0 < int(it) <= hf['maxiter'], 'invalid CPU RHF')
    macros, micros = map(int, one(log, r'\[CASOPT_PROF\] macros=(\d+) micros=(\d+)'))
    grad = float(one(log, rf'^ +{macros-1} +0 +\S+ +(\S+) +\S+ *$'))
    require(0 < macros <= cas['maxiter'] and 0 <= grad < cas['thresh'], 'CPU macro convergence')
    ci = re.findall(r'NATIVE_CSF_FCI_DONE roots=(\d+) iterations=(\d+) true_max_rms=(\S+) threshold=(\S+)', log)
    require(len(ci) >= macros and all(int(n) == len(roots) and 0 <= int(steps) <= cas['maxiter_fci']
            and 0 <= float(rms) <= float(limit) <= cas['thresh_fci'] for n, steps, rms, limit in ci),
            'CPU CI convergence')
    return dict(roots=roots, rhf=float(energy), residual=float(err), scf_iterations=int(it),
                macros=macros, micros=micros, printed_gradient=grad, last_ci_rms=float(ci[-1][2]),
                threads=int(one(log, r'using (\d+) threads per process')), wall=wall,
                method_s=methods(log, ['MOLECULE', 'HF', 'ACTIVE_GUESS', 'CASSCF', 'SAVE_REF']))


def restart(folder, cas, backend, threads):
    stem = backend + '.0.0'
    require(json.loads((folder/(stem+'.json')).read_text()) == restart_job(cas, backend),
            'unexpected restart input')
    log, wall = bench.read_log(folder, stem)
    require(wall and int(one(log, r'using (\d+) threads per process')) == threads, 'invalid restart')
    row = bench.parse_result(log, backend, 0)
    row.update(wall=wall, method_s=methods(log, ['LOAD_REF', 'NEVPT2']))
    if backend == 'cuda':
        require('NEVPT2_GRAM_FALLBACK' not in log and 'NEVPT2_HANDOFF' not in log, 'wrong CUDA route')
        row.update(gram_device=fields(log, 'NEVPT2_CUDA_GRAM'), external_gemm=fields(log, 'NEVPT2_GEMM'))
    return row


def reference_control(result, folder):
    """Hold the restart solver fixed and change only the CASSCF archive."""
    require(folder.name == result['case'], 'different molecular case')
    job, cas = bench.preparation(folder.name, True)
    bench.archive(folder, job, None)
    log, _ = bench.read_log(folder, 'prepare')
    roots = list(map(float, one(log, r'^\s*CUDA_CASSCF energies (.*)$').split()))
    row = restart(folder, cas, 'cuda', result['cpu_preparation']['threads'])
    require(roots == result['cuda_fused']['roots'] and roots[0] == row['ref'],
            'control requires the same reported GPU CASSCF energies')
    result['cuda_gpu_archive'] = row
    for label, left, right in [('change_archive', result['cuda_restart'], row),
                               ('gpu_archive_vs_fused', row, result['cuda_fused'])]:
        rows = {('reference', 0): {0: left}, (label, 0): {0: right}}
        result['accuracy'][label] = bench.compare(rows, [label], [0], 1, result['errors'])


def audit(folder, job, fused_dir, roots_log):
    prep = cpu_preparation(folder, job, roots_log)
    cas = job['bagel'][-2]
    cpu, gpu = [restart(folder, cas, b, prep['threads']) for b in ('reference', 'cuda')]
    fused = pipeline.read(fused_dir/'auto'/folder.name, folder.name, 'auto', 0)
    require(prep['threads'] == fused['threads'], 'thread counts differ')
    require(prep['roots'][0] == cpu['ref'] == gpu['ref'], 'different restart root')
    errors = []
    comparisons = {}
    for label, row in [('restart', gpu), ('fused', fused)]:
        rows = {('reference', 0): {0: cpu}, (label, 0): {0: row}}
        comparisons[label] = bench.compare(rows, [label], [0], 1, errors)

    for key, project in [('rhf', lambda r: [r['rhf']]), ('casscf', lambda r: r['roots']),
                         ('cas_gaps', lambda r: [b-a for a, b in combinations(r['roots'], 2)])]:
        delta = [abs(a-b) for a, b in zip(project(prep), project(fused), strict=True)]
        failed = sum(not d <= TOL for d in delta)
        if failed:
            errors.append(key)
        comparisons['fused'][key] = dict(checked=len(delta), failed=failed, abs_fallback=0,
                                         max_abs_Eh=max(delta, default=0.))
    return dict(case=folder.name, state=0, tolerance_Eh=TOL, cpu_preparation=prep,
                reference=cpu, cuda_restart=gpu, cuda_fused=fused, accuracy=comparisons, errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='case directory containing the CASSCF archive')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--run', type=Path, help='CUDA executable for independent restart')
    action.add_argument('--audit', type=Path, help='pipeline.py work directory with auto runs')
    parser.add_argument('--gpu-reference', action='store_true', help='run on a GPU-prepared archive')
    parser.add_argument('--control', type=Path, help='also audit a restart on the GPU-prepared archive')
    parser.add_argument('--roots', type=Path, help='archive_roots output')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if (args.audit and args.gpu_reference) or (args.run and args.control):
        parser.error('use --gpu-reference with --run and --control with --audit')
    job, cas = bench.preparation(args.folder.name, args.gpu_reference)
    bench.archive(args.folder, job, None)
    if args.run:
        bench.launch(args.run.resolve(), args.folder, 'cuda.0.0', restart_job(cas, 'cuda'))
    else:
        if not args.roots or not args.output:
            parser.error('--audit requires --roots and --output')
        result = audit(args.folder, job, args.audit, args.roots)
        if args.control:
            reference_control(result, args.control)
        bench.save(args.output, result)
        print(json.dumps(result['accuracy'], indent=2))
        raise SystemExit(int(bool(result['errors'])))
