#!/usr/bin/env python3
"""Compare XMS-CASPT2 variants on fixed SA-CASSCF archives, one process per run."""
import argparse
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from time import perf_counter


TOL = 1e-9
THRESH = 1e-10
MAXITER = 200


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, data):
    with path.open('x') as out:
        json.dump(data, out, allow_nan=False, indent=2)
        out.write('\n')


def job(options, table=None):
    opt = dict(enabled=True, auto_codegen=2, caspt2_iter_profile=True)
    opt.update(options)
    task = dict(title='smith', method='caspt2', ms=True, xms=True, sssr=True,
                shift=.2, shift_imag=True, frozen=True, thresh=THRESH,
                maxtile=24, maxiter=MAXITER, smith_opt=opt)
    if table:
        task.update(ci_basis='csf', csf_table=str(table))
    return dict(bagel=[dict(title='load_ref', file='ref'), task])


def one(pattern, text):
    matches = re.findall(pattern, text, re.M)
    require(len(matches) == 1, f'expected one {pattern}, found {len(matches)}')
    return matches[0]


def iterations(text, roots, expected):
    # The default energy mode prints only error and time until the last
    # iteration of each state, where the eight sector energies also appear.
    block = one(r'# +aibj .*?Etot +error +time([\s\S]*?)CASPT2_ITER_PROFILE', text)
    traces = []
    for line in block.splitlines():
        cells = line.split()
        if not cells or not cells[0].isdigit():
            continue
        if int(cells[0]) == 0:
            traces.append([])
        require(traces and len(traces[-1]) == int(cells[0]) < MAXITER and len(cells) in (3, 12),
                'malformed or missing iteration')
        require(all(math.isfinite(float(x)) for x in cells[1:]) and float(cells[-2]) >= 0,
                'invalid iteration value')
        traces[-1].append(float(cells[-2]))
    require(len(traces) == roots and sum(map(len, traces)) == expected,
            'inconsistent iteration counts')
    # Only a consistency check. Legacy residuals are printed to 7 decimal
    # places. The solver reports non-convergence explicitly, even on exit 0.
    require(all(t[-1] < THRESH for t in traces), 'nonzero final displayed residual')
    return traces


def parse(text, roots, csf=False, pipeline=False):
    require('EXCEPTION' not in text and 'Convergence not reached' not in text
            and 'XMS-CASPT2 rotation matrix' in text and 'SS-SR internal contraction' in text,
            'wrong method, exception or non-convergence')
    matches = re.findall(r'^CASPT2_ENERGY_FULLPREC state=(\d+) E=(\S+)', text, re.M)
    require([int(i) for i, _ in matches] == list(range(roots)), 'missing or duplicate XMS roots')
    states = [float(x) for _, x in matches]
    gaps = [b-a for a, b in combinations(states, 2)]
    require(all(map(math.isfinite, states + gaps)), 'invalid energy or gap')
    iters, execution, solver = one(r'^CASPT2_ITER_PROFILE iters=(\d+) .* exec_q=(\S+) .* solver=(\S+)', text)
    traces = iterations(text, roots, int(iters))
    summary = re.findall(r'CASPT2_STATE state=(\d+) iters=(\d+) residual=(\S+) converged=(\d+) gpu_steps=(\d+)', text)
    if 'CASPT2_STATE' in text:
        summary.sort(key=lambda line: int(line[0]))
        require(len(summary) == roots, 'missing state diagnostics')
        for i, (state, count, residual, ok, steps) in enumerate(summary):
            require(int(state) == i and int(steps) <= int(count) == len(traces[i])
                    and ok == '1' and 0 <= float(residual) < THRESH, 'invalid final state diagnostics')
    project, combine = one(r'^CASPT2_ITER_DETAIL tag=energy_ortho sol_project=(\S+) .* sol_combine=(\S+)', text)
    stages = dict(smith='METHOD: SMITH', mo='MO integral evaluation',
                  rdm_denom='RDM + denominator evaluation', energy='CASPT2 energy evaluation')
    if pipeline:
        stages.update(hf='METHOD: HF', casscf='METHOD: CASSCF')
    else:
        stages.update(load='METHOD: LOAD_REF')
    times = {k: float(one(re.escape(label) + r'\s+(\S+)', text)) for k, label in stages.items()}
    for tag, keys in (('MO', ('fock', 'k2ext')),
                      ('RDM', ('cache', 'contractions', 'append', 'other', 'diagonalize'))):
        prefix = f'CASPT2_{tag}_PROFILE'
        if prefix in text:
            fields = one(r'^[ \t]*' + prefix + ''.join(r'[ \t]+' + k + r'=(\S+)' for k in keys), text)
            times.update(zip(keys, map(float, fields)))
    # Summed over states, including any overlap due to state parallelism.
    times.update(exec_q_sum=float(execution), solver_sum=float(solver),
                 project_sum=float(project), combine_sum=float(combine))
    require(all(0 <= x < math.inf for x in times.values()), 'invalid timing')
    teams = re.findall(r'CASPT2 state-parallel: (\d+) teams x (\d+) inner threads', text)
    paths = dict(csf='NATIVE_CSF_RDM34F' in text or 'canonical 3-pair RDM34F' in text,
                 schur='aibj Schur elimination active' in text,
                 ortho='CASPT2 A1 pure-orthogonal' in text, v2_source='AUTO_CODEGEN_V2 active: CASPT2_sourceq' in text,
                 fused='FUSED_LINEAR_RM active' in text, teams=list(map(int, teams[0])) if teams else None,
                 gpu_steps=[int(row[4]) for row in summary] or None,
                 det=re.findall(r'CASPT2_DET_RDM [^\n]*', text),
                 gpu=re.findall(r'CASPT2_GPU_\w+[^\n]*', text))
    if 'CASPT2_SHARED_SOURCE' in text:
        line = one(r'(CASPT2_SHARED_SOURCE [^\n]+)', text)
        src = dict(field.split('=', 1) for field in line.split()[1:])
        require(int(src['states']) == roots and int(src['elements']) > 0 and int(src.get('failed', 0)) == 0,
                'invalid shared source')
        paths['shared_source'] = src
    require(not any(re.search(r'\bfailed=[1-9]|reason=(verification|nonfinite)', line)
                    for line in paths['gpu']), 'failed GPU audit')
    require(paths['csf'] == csf, 'unexpected RDM basis')
    require(not re.search(r'BAGEL_RMA_SCRATCH totals .*live_bytes=[1-9]', text), 'RMA storage still live')
    return dict(threads=int(one(r'using (\d+) threads per process', text)), paths=paths,
                states_Eh=states, gaps_Eh=gaps, seconds=times, converged=True,
                final_residuals=[float(row[2]) for row in summary] or None,
                iters=list(map(len, traces)), displayed_residuals=traces)


def compare(ref, run):
    result = {}
    for key in ('states', 'gaps'):
        a, b = ref[key+'_Eh'], run[key+'_Eh']
        require(len(a) == len(b), 'inconsistent number of states or gaps')
        errors = [abs(x-y) for x, y in zip(a, b)]
        result[key] = dict(checked=len(errors), failed=sum(x > TOL for x in errors), abs_fallback=0,
                           max_abs_Eh=max(errors, default=0.), abs_Eh=errors)
    residuals = [abs(x-y) for a, b in zip(ref['displayed_residuals'], run['displayed_residuals'])
                 for x, y in zip(a[:-1], b[:-1])]
    result['iterations'] = dict(common_unconverged_state_steps=len(residuals),
                                max_displayed_residual_difference=max(residuals, default=None),
                                states_Eh=None, gaps_Eh=None)
    return result


def record(path):
    stat = path.stat()
    return dict(name=path.name, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def launch(folder, exe, archive, spec):
    folder.mkdir(parents=True)
    (folder / 'ref.archive').symlink_to(archive)
    save(folder / 'job.json', spec)
    # libtool's BAGEL may be a launcher. Record the actual shared library too.
    files = [exe, exe.parent / '.libs' / 'BAGEL', exe.parent / '.libs' / 'libbagel.so']
    keys = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_PROC_BIND', 'OMP_PLACES', 'CUDA_VISIBLE_DEVICES')
    meta = dict(binary=[record(f) for f in files if f.is_file()], archive=record(archive),
                cpus=sorted(os.sched_getaffinity(0)), settings={k: os.getenv(k) for k in keys})
    cmd = ['/usr/bin/time', '-f', '%M', '-o', 'peak_kib', str(exe), 'job.json']
    with (folder / 'run.log').open('xb') as log:
        start = perf_counter()
        code = subprocess.run(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT).returncode
        meta.update(code=code, wall=perf_counter()-start, log_bytes=log.tell())
    save(folder / 'meta.json', meta)


def read_run(folder, archive, spec, roots, csf):
    meta = json.loads((folder / 'meta.json').read_text())
    log = folder / 'run.log'
    require(meta['code'] == 0 and meta['log_bytes'] == log.stat().st_size, 'failed process or truncated log')
    require((folder / 'ref.archive').samefile(archive) and meta['archive'] == record(archive)
            and json.loads((folder / 'job.json').read_text()) == spec, 'archive or input changed')
    result = parse(log.read_text(errors='replace'), roots, csf)
    result['peak_kib'] = int((folder / 'peak_kib').read_text())
    result['seconds']['wall'] = meta['wall']
    require(result['peak_kib'] > 0 and 0 < meta['wall'] < math.inf, 'invalid process measurements')
    result['metadata'] = meta
    return result


def benchmark(args, case, roots, programs, options):
    parent = args.archive_dir / case
    archive = (parent / 'ref.archive').resolve(strict=True)
    require(archive.stat().st_size > 0, 'empty archive')
    table = None
    if args.csf:
        tables = list(parent.glob('*.bgcsf'))
        require(len(tables) == 1, 'expected one CSF table')
        table = tables[0].resolve(strict=True)
    names = list(programs)
    runs, errors = {}, []
    for rep in range(args.repeat):
        offset = rep % len(names)
        for name in names[offset:] + names[:offset]:
            stem = f'{name}.{rep}'
            folder = args.output_dir / case / stem
            spec = job(options.get(name, {}), table)
            print(case, stem, flush=True)
            try:
                if not args.audit:
                    launch(folder, programs[name], archive, spec)
                runs[stem] = read_run(folder, archive, spec, roots, args.csf)
            except (ValueError, OSError, KeyError) as exc:
                errors.append(f'{stem}: {exc.strerror if isinstance(exc, OSError) else exc}')
    baseline = names[0]+'.0'
    stats, medians = {}, {}
    if baseline in runs:
        for stem, run in runs.items():
            if stem != baseline:
                stats[stem] = compare(runs[baseline], run)
    for name in names:
        samples = [runs[f'{name}.{i}'] for i in range(args.repeat) if f'{name}.{i}' in runs]
        if samples:
            times = {k: median(s['seconds'][k] for s in samples) for k in samples[0]['seconds']
                     if all(k in s['seconds'] for s in samples)}
            medians[name] = dict(samples=len(samples), seconds=times)
    failed = len(errors) + sum(s[k]['failed'] for s in stats.values() for k in ('states', 'gaps'))
    return dict(reference=baseline, runs=runs, errors=errors, comparisons=stats, medians=medians, failed=failed)


def named(items, sep, convert):
    result = {}
    for pair in items:
        name, _, value = pair.partition(sep)
        require(re.fullmatch(r'[\w-]+', name) and name not in result and value, 'invalid or duplicate name')
        result[name] = convert(value)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--cases', nargs='+', required=True, metavar='NAME:ROOTS')
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--variant', action='append', metavar='NAME=BAGEL')
    sources.add_argument('--gpu-residual', type=Path, metavar='BAGEL',
                         help='rotate cpu, gpu and resident variants of one executable')
    parser.add_argument('--verify', action='store_true', help='verify both GPU variants of --gpu-residual')
    parser.add_argument('--gpu-memory-mb', type=int, metavar='MIB',
                        help='device budget in MiB for both GPU variants of --gpu-residual')
    parser.add_argument('--options', action='append', default=[], metavar='NAME=JSON')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--csf', action='store_true', help='use the unique *.bgcsf beside each archive')
    parser.add_argument('--audit', action='store_true', help='read the same runs again without launching BAGEL')
    args = parser.parse_args()
    try:
        cases = named(args.cases, ':', int)
        if args.gpu_residual:
            require(not args.options, 'use --variant for custom --options')
            gpu = dict(gpu_rdm=True, gpu_subspace=True)
            if args.verify:
                gpu['gpu_verify'] = True
            if args.gpu_memory_mb is not None:
                require(args.gpu_memory_mb >= 0, 'negative GPU budget')
                gpu['gpu_device_mib'] = args.gpu_memory_mb
            options = dict(cpu={}, gpu=gpu, resident=dict(gpu, gpu_residual=True))
            programs = dict.fromkeys(options, args.gpu_residual.resolve())
        else:
            require(not args.verify and args.gpu_memory_mb is None,
                    '--verify and --gpu-memory-mb require --gpu-residual')
            programs = named(args.variant, '=', lambda p: Path(p).resolve())
            options = named(args.options, '=', json.loads)
        require(args.repeat > 0 and min(cases.values()) > 0, 'nonpositive repeat or root count')
        require(options.keys() <= programs.keys() and all(isinstance(o, dict) for o in options.values()),
                'options must be JSON objects for declared variants')
        if not args.audit:
            require(all(p.is_file() and os.access(p, os.X_OK) for p in programs.values()), 'missing executable')
            require(not args.output_dir.exists() or not any(args.output_dir.iterdir()), 'use an empty output directory')
            args.output_dir.mkdir(parents=True, exist_ok=True)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    report = dict(tolerance_Eh=TOL, threshold=THRESH, csf=args.csf, repeat=args.repeat,
                  options=options, cases={}, failed=0)
    for case, roots in cases.items():
        try:
            result = benchmark(args, case, roots, programs, options)
        except (ValueError, OSError) as exc:
            result = dict(errors=[exc.strerror if isinstance(exc, OSError) else str(exc)], failed=1)
        report['cases'][case] = result
        report['failed'] += result['failed']
    out = args.output_dir / ('audit.json' if args.audit else 'results.json')
    save(out, report)
    print(out.name, 'failed', report['failed'])
    return int(report['failed'] != 0)


if __name__ == '__main__':
    raise SystemExit(main())
