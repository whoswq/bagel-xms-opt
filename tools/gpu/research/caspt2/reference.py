#!/usr/bin/env python3
"""Alternate stable CASSCF probes under the caller's GPU lock, starting at RHF."""
import argparse
import os
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'casscf' / 'stable'))
from audit import compare, one, read_run, summarize
from run import environment, launch
from settings import CASES as CASSCF_CASES, FINAL_EH, file_record, job, require, template, write_report
from tools.gpu.bench.prepare import PRECISIONS

# The paired PT2 drivers use the ordinary probe, without a per-root CI workspace.
CASES = {name: profile for name, profile in CASSCF_CASES.items() if not profile.gpu_only}


def sample(args, name, tag, exe, gpu, post_casscf=None, audit=False):
    folder = args.output_dir / name / tag
    if not audit:
        folder.mkdir(parents=True)
    spec = job(name, gpu, args.tables)
    if gpu:
        spec['bagel'][0]['gpu']['precision'] = args.precision
    device = os.getenv('CUDA_VISIBLE_DEVICES', '0') if gpu else ''
    require(not gpu or device.isdecimal(), 'expected one GPU index')
    env = environment(device)
    meta = dict(binary=file_record(exe), cpus=sorted(os.sched_getaffinity(0)), gpu=device,
                table=file_record(Path(spec['bagel'][-1]['csf_table'])),
                settings={k: v for k, v in env.items() if k.startswith(('MKL_', 'OMP_', 'CUDA_VISIBLE_DEVICES'))})
    if post_casscf is not None:
        spec['bagel'].append(post_casscf)
    # The caller holds the shared device lock. The stable launcher also
    # serializes access to its output directory using a separate file.
    require(audit or launch(exe, spec, folder, name, gpu, args.output_dir / '.run.lock', meta, env),
            'probe failed or did not converge')
    logdir = folder / (name + ('-gpu-1' if gpu else '-cpu'))
    row, frames = read_run(logdir, name, gpu, post_casscf=post_casscf,
                           precision=args.precision if gpu else None)
    require(row['metadata']['binary'] == meta['binary'], 'probe changed')
    if post_casscf is not None:
        from bench import parse
        row['xms'] = parse((logdir / 'run.log').read_text(), spec['bagel'][3]['nstate'], True, pipeline=True)
    row['denom_s'] = row['stages_s']['denom']
    if gpu:
        log = (logdir / 'run.log').read_text()
        calls = int(one(r'CUDA_CI rows=.*? denominator=(\d+)', log))
        require(calls > 0, 'CUDA CI denominator not exercised')
        guess = row['guess']
        a = guess['nact']
        n = guess['nclosed'] + a + guess['external']
        # Analytical H2D sizes for fock() only, including the one-body density.
        row['denominator'] = dict(calls=calls, nmo=n, nact=a, full_bytes_per_call=8*(2*n*n+a*a),
                                  compact_bytes_per_call=8*(2*n+2*a*a))
    return row, frames


def measure(args, name, variants):
    runs, errors, medians = {}, {}, {}
    names = list(variants)
    order = [('cpu', args.cpu, False)] if args.cpu else []
    for i in range(args.repeat):
        offset = i % len(names)
        order.extend((f'{v}.{i}', variants[v], True) for v in names[offset:] + names[:offset])
    for tag, exe, gpu in order:
        try:
            runs[tag], _ = sample(args, name, tag, exe, gpu)
        except (OSError, ValueError, KeyError) as exc:
            errors[tag] = exc.strerror if isinstance(exc, OSError) else str(exc)
    for v in names:
        rows = [r for tag, r in runs.items() if tag.startswith(v + '.')]
        if rows:
            medians[v] = dict(samples=len(rows), **{k: median(r[k] for r in rows)
                              for k in ('wall_s', 'hf_s', 'casscf_s', 'denom_s')})
    roots = template(name)['bagel'][-1]['nstate']
    checks = {}
    for ref in [names[0]+'.0'] + (['cpu'] if args.cpu else []):
        differences = []
        for tag, _, gpu in order:
            if gpu and tag != ref:
                differences.extend(compare(runs.get(ref), runs.get(tag), roots))
        checks[ref] = summarize(differences)
    eri = [r['eri'] for tag, r in runs.items() if tag != 'cpu']
    absent = len(names)*args.repeat - len(eri)
    integrals = dict(checked=len(eri), missing=absent, failed=absent+sum(e['failed'] for e in eri),
                     abs_fallback=sum(e['abs_fallback'] for e in eri))
    passed = not errors and not absent and all(e.get('accuracy') != 'investigate' for e in eri) and all(
        item['accuracy'] != 'investigate' for summary in checks.values() for item in summary.values())
    return dict(runs=runs, checks=checks, active_integrals=integrals, medians=medians, errors=errors, passed=passed)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tables', type=Path)
    ap.add_argument('output_dir', type=Path)
    ap.add_argument('--cases', nargs='+', required=True, choices=CASES)
    ap.add_argument('--variant', action='append', required=True, metavar='NAME=PROBE')
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--precision', choices=PRECISIONS, default='fast')
    ap.add_argument('--cpu', type=Path, help='optional probe for a single independent CPU solve per case')
    args = ap.parse_args()
    require(args.repeat > 0 and len(set(args.cases)) == len(args.cases), 'invalid cases or repeat count')
    variants = {}
    for item in args.variant:
        label, _, path = item.partition('=')
        require(re.fullmatch(r'[\w-]+', label) and label not in variants and path, 'invalid variant')
        variants[label] = Path(path).resolve(strict=True)
    if args.cpu:
        args.cpu = args.cpu.resolve(strict=True)
    require(not args.output_dir.exists() or not any(args.output_dir.iterdir()), 'use an empty output directory')
    cases = {name: measure(args, name, variants) for name in args.cases}
    failures = sum(not case['passed'] for case in cases.values())
    write_report(args.output_dir / 'results.json',
                 dict(precision=args.precision, cases=cases, tolerance_Eh=FINAL_EH, failed_cases=failures))
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
