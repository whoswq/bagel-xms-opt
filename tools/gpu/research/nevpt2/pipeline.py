#!/usr/bin/env python3
"""Run and compare complete single-root RHF, SA-CASSCF and SC-NEVPT2 calculations."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import median

from bench import (TOL, STAGES, compare, launch, link_table, parse_result, preparation, read_log,
                   require, save)
from tools.gpu.bench.accuracy import measure
from tools.gpu.bench.prepare import PRECISIONS
from tools.gpu.bench.report import precision_errors
from tools.gpu.bench.timings import observe


def inputs(name, mode, precision='fast'):
    require(mode in ('base', 'reuse') and precision in PRECISIONS, 'invalid mode or precision')
    job, cas = preparation(name, True)
    job['bagel'].pop()
    job['bagel'][0]['gpu']['precision'] = precision
    options = dict(profile=True, backend='cuda', gpu_gram=True, reuse_df=mode == 'reuse')
    job['bagel'].append(dict(title='nevpt2', istate=0, ci_basis='csf', csf_table=cas['csf_table'],
                             nevpt2_opt=options))
    return job


def one(text, pattern):
    hits = re.findall(pattern, text, re.M)
    require(len(hits) == 1, f'expected one {pattern}, found {len(hits)}')
    return hits[0]


def fields(text, name):
    parts = one(text, rf'^{name} (.*)$').split()
    pairs = dict(p.split('=', 1) for p in parts)
    require(len(pairs) == len(parts), f'duplicate {name} fields')
    return pairs


def check_routes(row, mode):
    gram, handoff = row['gram_device'], row['handoff']
    require(handoff['store'] == 'device' and int(handoff['retained_bytes']) > 0
            and handoff['host_ao'] == '0' and handoff['vi_download'] == '0',
            'expected device handoff without AO or VI export')
    require(0 < int(gram['tile']) <= row['gram']['rows'] and int(gram['bytes']) > 0
            and gram['device_csf'] in ('0', '1') and int(gram['h2d']) > 0 and int(gram['d2h']) > 0,
            'invalid Gram transfer counters')
    for route, key in ((gram, 'err_e15'), (row['external_gemm'], 'error')):
        ozaki, fp64, probes, rejected, fallback = (int(route[k]) for k in
            ('ozaki', 'fp64', 'probes', 'rejected', 'abs_fallback'))
        require(min(ozaki, fp64, probes, rejected, fallback) >= 0 and ozaki + fp64 > 0
                and rejected + fallback <= probes <= ozaki + fp64
                and (not ozaki or probes > rejected) and (mode != 'off' or not (ozaki or probes))
                and 0 <= float(route[key]) < math.inf and 0 <= float(route['ratio']) < math.inf,
                'invalid matrix multiply counters')


def read(folder, name, mode, index, precision):
    stem = 'run' + str(index)
    spec = inputs(name, mode, precision)
    require(json.loads((folder / (stem + '.json')).read_text()) == spec, 'unexpected benchmark input')
    meta = json.loads((folder / (stem + '.meta.json')).read_text())
    log, wall = read_log(folder, stem)
    errors = list(precision_errors(observe(log, ('energy',))['coverage'], precision, 'sc-nevpt2'))
    require(not errors, ', '.join(errors))
    require(wall and 'SCF iteration converged.' in log and 'Second-order optimization converged.' in log
            and 'NEVPT2_GRAM_FALLBACK' not in log and 'CUDA DF-RHF' in log, 'solver did not converge on GPU')
    _, hf, _, cas, _ = spec['bagel']
    row = parse_result(log, 'cuda', 0)
    row['wall'] = wall
    row['threads'] = int(one(log, r'using (\d+) threads per process'))
    require(row['threads'] == int(meta['settings']['OMP_NUM_THREADS']) ==
            int(meta['settings']['MKL_NUM_THREADS']), 'inconsistent thread counts')
    row['run'] = {k: meta[k] for k in ('bytes', 'modified_ns', 'log_bytes')}
    energy, err, iterations = one(log, r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)')
    row.update(rhf=float(energy), residual=float(err), scf_iterations=int(iterations))
    require(math.isfinite(row['rhf']) and 0 <= row['residual'] < hf['thresh'] and
            0 < row['scf_iterations'] <= hf['maxiter'], 'RHF residual or iteration limit')
    roots = list(map(float, one(log, r'^\s*CUDA_CASSCF energies (.*)$').split()))
    require(len(roots) == cas['nstate'] and all(map(math.isfinite, roots)) and
            abs(roots[0]-row['ref']) <= TOL, 'invalid CASSCF roots')
    row['roots'] = roots
    row['macros'], row['micros'] = map(int, one(log, r'\[CASOPT_PROF\] macros=(\d+) micros=(\d+)'))
    ci = re.findall(r'NATIVE_CSF_FCI_DONE roots=(\d+) iterations=(\d+) true_max_rms=(\S+) threshold=(\S+)', log)
    require(0 < row['macros'] <= cas['maxiter'] and len(ci) >= row['macros'] and
            all(int(n) == len(roots) and int(steps) <= cas['maxiter_fci']
                and 0 <= float(rms) <= float(limit) <= cas['thresh_fci'] for n, steps, rms, limit in ci),
            'CI residual or iteration limit')
    row['last_ci_rms'] = float(ci[-1][2])
    row['eri'] = [dict(checked=int(size), error=float(err), abs_fallback=int(fb), failed=int(bad))
                  for size, err, fb, bad in re.findall(
                      r'CUDA_CAS_ERI checked=(\d+).*?norm_error=(\S+) abs_fallback=(\d+) failed=(\d+)', log)]
    for record in row['eri']:
        require(record['checked'] == row['nact']**4 and math.isfinite(record['error'])
                and not record['failed'], 'failed active integral check')
    for title in ('MOLECULE', 'HF', 'ACTIVE_GUESS', 'CASSCF'):
        seconds = float(one(log, rf'METHOD: {title}\s+(\S+)'))
        require(0 <= seconds < math.inf, f'invalid time for {title}')
        row[title.lower()] = seconds
    row['gram_device'] = fields(log, 'NEVPT2_CUDA_GRAM')
    if mode != 'base':
        row['handoff'] = fields(log, 'NEVPT2_HANDOFF')
        row['external_gemm'] = fields(log, 'NEVPT2_GEMM')
        check_routes(row, 'off' if precision == 'fp64' else 'auto')
    return row


def compare_runs(base, test):
    failures = []
    rows = {('base', r): {0: x} for r, x in enumerate(base)}
    rows.update({('test', r): {0: x} for r, x in enumerate(test)})
    require(len(base) == len(test) > 0, 'unmatched samples')
    require(len({x['threads'] for x in base + test}) == 1, 'thread counts differ')
    # Compare every repeat, including baseline repeats, to the same initial run.
    stats = compare(rows, ['base', 'test'], [0], len(base), failures, 'base')
    for label, project in [('rhf', lambda r: [r['rhf']]), ('casscf', lambda r: r['roots']),
                           ('cas_gaps', lambda r: [b-a for a, b in combinations(r['roots'], 2)])]:
        diffs = [abs(a-b) for row in base[1:]+test
                 for a, b in zip(project(base[0]), project(row), strict=True)]
        stats[label] = dict(checked=len(diffs), max_abs_Eh=max(diffs, default=0.),
                            failed=sum(d > TOL for d in diffs), abs_fallback=0)
        stats[label]['accuracy'] = measure(stats[label]['max_abs_Eh'], TOL)['accuracy']
        if stats[label]['accuracy'] == 'investigate':
            failures.append(label)
    keys = (*STAGES, 'wall', 'molecule', 'hf', 'active_guess', 'casscf')
    times = {label: {k: median(x[k] for x in samples) for k in keys}
             for label, samples in [('base', base), ('test', test)]}
    return dict(runs=dict(base=base, test=test), median_s=times, accuracy=stats, errors=failures)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--cases', nargs='+', required=True)
    ap.add_argument('--mode', choices=['base', 'reuse'], required=True,
                    help='disable or enable the CASSCF DF handoff')
    ap.add_argument('--precision', choices=PRECISIONS, default='fast')
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--start', type=int, default=0, help='index of the first additional run')
    ap.add_argument('--tables', type=Path)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument('--run', type=Path)
    action.add_argument('--audit', type=Path)
    args = ap.parse_args()
    require(args.repeat > 0 and len(set(args.cases)) == len(args.cases), 'invalid repeats or case list')
    require(args.start >= 0 and (not args.start or args.run), '--start applies only to runs')
    work = args.work / args.precision
    cases = {}
    for name in args.cases:
        folder = work / args.mode / name
        if args.run:
            require(args.tables is not None, '--tables required for runs')
            job = inputs(name, args.mode, args.precision)
            folder.mkdir(exist_ok=True, parents=True)
            link_table(folder, args.tables, job['bagel'][-1]['csf_table'])
            for i in range(args.start, args.start + args.repeat):
                launch(args.run.resolve(), folder, 'run'+str(i), job)
                row = read(folder, name, args.mode, i, args.precision)
                print(name, i, row['wall'], row['seconds'], flush=True)
        else:
            require(args.mode != 'base', 'choose a candidate to audit')
            def samples(tag):
                return [read(work/tag/name, name, tag, i, args.precision) for i in range(args.repeat)]
            cases[name] = compare_runs(samples('base'), samples(args.mode))
    if args.audit:
        failed = sum(bool(case['errors']) for case in cases.values())
        save(args.audit, dict(mode=args.mode, precision=args.precision, cases=cases,
                              failed_cases=failed, tolerance_Eh=TOL))
        return int(bool(failed))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
