#!/usr/bin/env python3
"""Rotate GPU XMS probes from RHF through PT2 under the caller's device lock."""
import argparse
from pathlib import Path
from statistics import median

import bench
import reference as ref
from check_results import check_pipeline


def measure(args, name):
    cas = ref.job(name, True, args.tables)['bagel'][-1]
    opts = dict(gpu_rdm=True, gpu_subspace=True, gpu_residual=True)
    variants = dict(previous=(args.previous, opts), reuse=(args.probe, dict(opts, reuse_df=True)))
    if args.upload:
        variants['upload'] = args.probe, dict(opts, gpu_df=True)
    if args.ozaki:
        variants['auto'] = args.probe, dict(opts, reuse_df=True, ozaki='auto')
    names = list(variants)
    runs, checks, errors, medians = {}, {}, {}, {}
    failed = 0
    for i in range(args.repeat):
        k = i % len(names)
        for label in names[k:] + names[:k]:
            tag = f'{label}.{i}'
            print(name, tag, flush=True)
            exe, options = variants[label]
            task = bench.job(options, cas['csf_table'])['bagel'][-1]
            try:
                row, frames = ref.sample(args, name, tag, exe, True, task, args.audit)
                xms = row['xms']
                check_pipeline(xms, options)
                if row['eri'] is not None:
                    failed += row['eri']['failed']
                if tag == 'previous.0':
                    baseline, steps = row, frames
                elif 'previous.0' in runs:
                    final = ref.summarize(ref.compare(baseline, row, cas['nstate']))
                    pt2 = bench.compare(baseline['xms'], xms)
                    checks[tag] = dict(reference=final, intermediate=ref.trajectory(steps, frames), xms=pt2)
                    failed += sum(r['failed'] for r in final.values()) + pt2['states']['failed'] + pt2['gaps']['failed']
                runs[tag] = row
            except (OSError, ValueError, KeyError) as exc:
                errors[tag] = exc.strerror if isinstance(exc, OSError) else str(exc)
    for label in names:
        rows = [row for tag, row in runs.items() if tag.startswith(label + '.')]
        if rows:
            times = {k: median(row['xms']['seconds'][k] for row in rows)
                     for k in ('hf', 'casscf', 'smith', 'fock', 'k2ext', 'energy')}
            medians[label] = dict(samples=len(rows), wall=median(row['wall_s'] for row in rows), **times)
    return dict(runs=runs, comparisons=checks, errors=errors, medians=medians, failed=failed + len(errors))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('tables', 'output_dir', 'previous', 'probe'):
        ap.add_argument(arg, type=Path)
    ap.add_argument('--cases', nargs='+', choices=ref.CASES, required=True)
    ap.add_argument('--repeat', type=int, default=3)
    ap.add_argument('--upload', action='store_true', help='also measure GPU DF with host AO input')
    ap.add_argument('--ozaki', action='store_true', help='also measure the automatic Ozaki II selection')
    ap.add_argument('--audit', action='store_true')
    args = ap.parse_args()
    args.previous = args.previous.resolve(strict=True)
    args.probe = args.probe.resolve(strict=True)
    bench.require(args.repeat > 0 and len(set(args.cases)) == len(args.cases), 'invalid cases or repeat')
    if not args.audit:
        args.output_dir.mkdir(parents=True)
    cases = {name: measure(args, name) for name in args.cases}
    failed = sum(case['failed'] for case in cases.values())
    path = args.output_dir / ('audit.json' if args.audit else 'results.json')
    ref.write_report(path, dict(cases=cases, failed=failed, tolerance_Eh=bench.TOL))
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
