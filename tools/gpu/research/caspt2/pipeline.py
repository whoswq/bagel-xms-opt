#!/usr/bin/env python3
"""Run CPU and single-GPU probes with independent references through XMS-CASPT2."""
import argparse
from pathlib import Path

import bench
from check_results import check_pipeline
import reference as ref


def measure(args, name):
    runs, steps, errors = {}, {}, {}
    cas = ref.job(name, True, args.tables)['bagel'][-1]
    for gpu in (False, True):
        label = 'gpu' if gpu else 'cpu'
        options = dict(gpu_subspace=gpu, gpu_rdm=gpu)
        if gpu and args.gpu_residual:
            options['gpu_residual'] = True
            if args.gpu_df != 'off':
                options.update(gpu_df=True, reuse_df=args.gpu_df == 'reuse', ozaki=args.ozaki)
            if args.verify:
                options['gpu_verify'] = True
        task = bench.job(options, cas['csf_table'])['bagel'][-1]
        try:
            runs[label], steps[label] = ref.sample(args, name, label, args.probe, gpu, task, args.audit)
            if gpu and args.gpu_residual:
                check_pipeline(runs[label]['xms'], options)
        except (OSError, ValueError, KeyError) as exc:
            errors[label] = exc.strerror if isinstance(exc, OSError) else str(exc)
    result = dict(runs=runs, errors=errors, failed=1)
    if not errors:
        cpu, gpu = runs['cpu'], runs['gpu']
        checks = ref.summarize(ref.compare(cpu, gpu, cas['nstate']))
        xms = bench.compare(cpu['xms'], gpu['xms'])
        failed = sum(d['failed'] for d in checks.values())
        result['raw_eri_checked'] = gpu['eri'] is not None
        if result['raw_eri_checked']:
            failed += gpu['eri']['failed']
        failed += xms['states']['failed'] + xms['gaps']['failed']
        result.update(checks=checks, intermediate=ref.trajectory(steps['cpu'], steps['gpu']),
                      xms=xms, failed=failed)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tables', type=Path)
    ap.add_argument('output_dir', type=Path)
    ap.add_argument('probe', type=Path)
    ap.add_argument('--cases', nargs='+', required=True, choices=ref.CASES)
    ap.add_argument('--gpu-residual', action='store_true', help='enable the resident GPU residual in XMS')
    ap.add_argument('--gpu-df', choices=['off', 'upload', 'reuse'], default='off')
    ap.add_argument('--ozaki', choices=['off', 'check', 'auto'], default='off')
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--audit', action='store_true', help='recheck existing jobs')
    args = ap.parse_args()
    bench.require(args.gpu_residual or (args.gpu_df == 'off' and not args.verify), 'use --gpu-residual')
    bench.require(args.gpu_df != 'off' or args.ozaki == 'off', 'use --gpu-df with --ozaki')
    args.probe = args.probe.resolve(strict=True)
    bench.require(len(set(args.cases)) == len(args.cases), 'duplicate case')
    if not args.audit:
        args.output_dir.mkdir(parents=True)
    cases = {name: measure(args, name) for name in args.cases}
    failed = sum(case['failed'] for case in cases.values())
    path = args.output_dir / ('audit.json' if args.audit else 'results.json')
    ref.write_report(path, dict(cases=cases, failed=failed, tolerance_Eh=bench.TOL))
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
