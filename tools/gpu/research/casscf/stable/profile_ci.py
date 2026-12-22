"""Inspect Nsight traces separately from profiler-free CI timings."""
import argparse
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import median

import audit
from settings import CASES, FINAL_EH, file_record, job, require, same_file, write_report


TPE_STEPS = 3


def short_tpe(tables):
    spec = job('tpe', True, tables)
    spec['bagel'][-1]['maxiter'] = TPE_STEPS
    return spec


def check_short(folder):
    spec = json.loads((folder / 'input.json').read_text())
    table = Path(spec['bagel'][-1]['csf_table'])
    require(spec == short_tpe(table.parent), 'Not the three-step TPE profiling input')
    mol, hf, guess, cas = spec['bagel']
    text = (folder / 'profile.log').read_text()
    require('SCF iteration converged.' in text and 'CAS_FINAL' not in text and 'CUDA_RESIDENT_SCF' in text
            and 'CASOPT trust-region rejected step' not in text
            and 'Second-order optimization converged.' not in text
            and re.findall('EXCEPTION RAISED: *(.*)', text) ==
            ['Max iteration reached during the second-order optimization.'],
            'Expected only the explicit TPE macro limit')
    threads = int(audit.one(r'using (\d+) threads per process', text))
    nao, aux = map(int, audit.one(r'CUDA DF-RHF device=0 n=(\d+) aux=(\d+)', text))
    require(threads == CASES['tpe'].threads and aux > 0
            and nao == int(audit.one(r'Number of basis functions:\s*(\d+)', text)), 'Wrong TPE setup')
    e, rms, iterations = audit.one(r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)', text)
    require(math.isfinite(float(e)) and 0 <= float(rms) < hf['thresh']
            and 0 < int(iterations) <= hf['maxiter'], 'RHF residual or iteration limit')
    initial = audit.read_guess(folder / guess['diagnostics'], 'tpe', guess, float(e))
    frames = re.findall(r'^STEP_RESULT (\d+) (.*)$', text, re.M)
    walls = re.findall(r'^MACRO_WALL (\d+) (\S+)$', text, re.M)
    residuals = re.findall(r'^STEP_RMS (\d+) (\S+) (\S+)$', text, re.M)
    ci = re.findall(r'NATIVE_CSF_FCI_DONE roots=(\d+) iterations=(\d+) true_max_rms=(\S+) threshold=(\S+)', text)
    steps = list(range(TPE_STEPS))
    require([int(i) for i, _ in frames] == [int(i) for i, _ in walls] == steps
            and [int(row[0]) for row in residuals] == steps and len(ci) == len(steps)
            and all(0 < float(t) < math.inf for _, t in walls), 'Missing TPE macro step')
    for (_, grad, err), (roots, count, actual, limit) in zip(residuals, ci, strict=True):
        require(cas['thresh'] <= float(grad) < math.inf and int(roots) == cas['nstate']
                and 0 <= int(count) <= cas['maxiter_fci']
                and 0 <= float(err) == float(actual) <= float(limit) <= cas['thresh_fci'],
                'Invalid short-run CI or orbital residual')
    energies = {int(i): audit.vector(values, cas['nstate']) for i, values in frames}
    require(all(math.isfinite(v) for row in energies.values() for v in audit.gaps(row)), 'Nonfinite gap')
    return dict(converged=False, table=file_record(table), threads=threads, nao=nao, naux=aux,
                rhf_Eh=float(e), rhf_steps=int(iterations), sources=initial['sources'],
                macro_s=[float(t) for _, t in walls], micro_lines=text.count('res :'),
                steps_Eh=energies)


def trace_device(db):
    devices = db.execute("""
        SELECT DISTINCT g.name, g.uuid FROM TARGET_INFO_GPU AS g
        JOIN CUPTI_ACTIVITY_KIND_KERNEL AS k ON g.id=k.deviceId
    """).fetchall()
    require(len(devices) == 1 and devices[0][1], 'Expected one identifiable GPU in the trace')
    return dict(name=devices[0][0], uuid=devices[0][1])


def memory_stats(db):
    """Summarize explicit copies and tracked live CUDA device allocations."""
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    result = {}
    if 'CUPTI_ACTIVITY_KIND_MEMCPY' in tables:
        rows = db.execute("""
            SELECT e.name, COUNT(*), SUM(c.bytes), MIN(c.bytes)
            FROM CUPTI_ACTIVITY_KIND_MEMCPY AS c
            JOIN ENUM_CUDA_MEMCPY_OPER AS e ON e.id=c.copyKind
            GROUP BY e.name
        """).fetchall()
        require(all(n > 0 and smallest >= 0 for _, n, _, smallest in rows), 'Invalid copy trace')
        result['copies'] = {k: dict(calls=n, bytes=b) for k, n, b, _ in rows}
    if 'CUDA_GPU_MEMORY_USAGE_EVENTS' in tables:
        # The RHF stage can determine the peak even if the CI workspace shrinks.
        # Use the first horizontal CSF packing kernel as an explicit boundary.
        start, = db.execute("""
            SELECT MIN(k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
            JOIN StringIds AS s ON k.demangledName=s.id WHERE s.value LIKE '%ci_sigma::pack_rows%'
        """).fetchone()
        live = peak = ci_peak = 0
        for at, size, op in db.execute("""
            SELECT m.start, m.bytes, m.memoryOperationType FROM CUDA_GPU_MEMORY_USAGE_EVENTS AS m
            JOIN ENUM_CUDA_MEM_KIND AS e ON e.id=m.memKind
            WHERE e.name='CUDA_MEMOPR_MEMORY_KIND_DEVICE' ORDER BY m.start, m.rowid
        """):
            require(op in (0, 1) and size >= 0, 'Invalid CUDA allocation event')
            if start is not None and at >= start:
                ci_peak = max(ci_peak, live)
            live += size if op == 0 else -size
            require(live >= 0, 'CUDA allocation trace starts mid-run')
            peak = max(peak, live)
        require(peak > 0 and live == 0, 'Incomplete CUDA allocation trace')
        result['device_peak_bytes'] = peak
        if start is not None:
            result['peak_from_csf_pack_bytes'] = ci_peak
    return result


def launch_times(db):
    """Match runtime calls and kernels in a single-process Nsight trace."""
    rows = db.execute("""
        SELECT s.value, r.end-r.start, k.end-k.start
        FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
        JOIN CUPTI_ACTIVITY_KIND_KERNEL AS k ON k.correlationId=r.correlationId
        JOIN StringIds AS s ON s.id=k.demangledName
        ORDER BY r.end-r.start DESC LIMIT 10
    """).fetchall()
    require(rows and all(host >= 0 and gpu >= 0 for _, host, gpu in rows), 'Invalid CUDA launch times')
    return [dict(kernel=kernel, host_ms=host/1.e6, device_ms=gpu/1.e6) for kernel, host, gpu in rows]


def kernels(path, match=(), launches=False):
    # Entire trace, including RHF. Kernel sums can overlap and are not wall time.
    with sqlite3.connect(path.resolve(strict=True).as_uri() + '?mode=ro', uri=True) as db:
        device = trace_device(db)
        memory = memory_stats(db)
        calls = launch_times(db) if launches else []
        rows = db.execute("""
            SELECT s.value, COUNT(*), SUM(k.end-k.start)
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k JOIN StringIds AS s ON k.demangledName=s.id
            GROUP BY s.value ORDER BY SUM(k.end-k.start) DESC
        """).fetchall()
    require(rows and all(count > 0 and ns >= 0 for _, count, ns in rows), 'Invalid CUDA trace')
    selected = {}
    for pattern in match:
        hits = [r for r in rows if pattern in r[0]]
        require(pattern and hits, f'No kernel matches {pattern!r}')
        selected[pattern] = dict(calls=sum(r[1] for r in hits), seconds=sum(r[2] for r in hits)*1.e-9)
    return dict(device=device, memory=memory, launches=sum(r[1] for r in rows), kernel_sum_s=sum(r[2] for r in rows)*1.e-9,
                selected=selected, slowest_launches=calls,
                top=[dict(kernel=k, calls=count, seconds=ns*1.e-9) for k, count, ns in rows[:10]])


def measure(root, name, minimum, extrapolate=False):
    # Short TPE profiles cannot satisfy case_report's convergence checks.
    report, _ = audit.case_report(root, name, minimum, 'gpu' if extrapolate else None)
    require(report['complete'] and report['accuracy'] != 'investigate', f"{name}: {report['status']} {report['invalid']}")
    samples = []
    for tag, run in report['runs'].items():
        if '-gpu-' not in tag:
            continue
        require(run['threads'] == CASES[name].threads, f'Wrong host threads for {tag}')
        text = (root / tag / 'run.log').read_text()
        counts = audit.one(r'CUDA_CI rows=\d+ states=\d+ solves=(\d+) iterations=(\d+) davidson_images=(\d+)', text)
        plan = re.findall(r'CUDA_CI_PLAN .*?solver=(\w+) gram=(\w+) rotation=(\w+)', text)
        dense = int(audit.one(r'CUDA_CI rows=.*? dense_solves=(\d+)', text))
        require(0 <= dense <= int(counts[0]) and (plan or dense == int(counts[0])),
                'Missing CI solver record')
        restarts = re.findall(r'CUDA_CI rows=.*? davidson_restarts=(\d+)', text)
        latency = {key: float(value) for key, value in
                   re.findall(r'\b(launch(?:_min|_max)?_us)=([\d.]+)', text)}
        rss = int((root / tag / 'time.txt').read_text().split()[3])
        require(rss > 0, f'Missing maximum RSS for {tag}')
        peak = re.findall(r'CUDA_CI rows=.*? peak_bytes=(\d+)', text)
        probes = re.findall(r'CUDA_(?:CAS_HALF_CACHE|CI_SIGMA|CI_OCCUPATION) .*', text)
        samples.append(dict(tag=tag, wall_s=run['wall_s'], casscf_s=run['casscf_s'],
                            ci_rdm_s=run['stages_s']['fci_rdm'], solver=plan, latency=latency,
                            max_rss_KiB=rss, tracked_peak_bytes=int(peak[0]) if peak else None,
                            probes=probes, extrapolated_steps=run['extrapolated_steps'],
                            fallbacks=text.count('CUDA_CI_DAVIDSON_FALLBACK '), dense_solves=dense,
                            restarts=int(restarts[0]) if restarts else None,
                            solves=int(counts[0]), iterations=int(counts[1]), images=int(counts[2]),
                            steps=[run[k] for k in ('rhf_steps', 'macros', 'micros', 'rejected')],
                            log='run.log'))
    metas = [report['runs'][r['tag']]['metadata'] for r in samples]
    require(all(meta == metas[0] for meta in metas), f'Different GPU conditions for {name}')
    references = {ref: {k: report['runs'][ref][k] for k in ('rhf_Eh', 'states_Eh', 'threads', 'macros', 'micros')}
                  for ref in report['acceptance_references']}
    gpu_only = CASES[name].gpu_only
    return dict(samples=samples, metadata=metas[0], checks=report['checks'],
                cpu_logs={} if gpu_only else references, gpu_references=references if gpu_only else {},
                medians={k: median(r[k] for r in samples) for k in ('wall_s', 'casscf_s', 'ci_rdm_s')})


def compare(before, after):
    def conditions(d):
        return {k: v for k, v in d['metadata'].items() if k != 'binary'}
    require(conditions(before) == conditions(after) and before['cpu_logs'] == after['cpu_logs'],
            'Different inputs, CPU references, device or host conditions')
    require(len(before['samples']) == len(after['samples']), 'Unbalanced measurement count')
    records = before['samples'] + after['samples']
    work = ('solves', 'iterations', 'images', 'dense_solves', 'fallbacks')
    return dict(same_outer_work=all(r['steps'] == records[0]['steps'] for r in records),
                same_ci_work=all(r[key] == records[0][key] for r in records for key in work),
                same_solver=all((r['solver'], r['dense_solves']) ==
                                (records[0]['solver'], records[0]['dense_solves']) for r in records),
                before=before, after=after,
                elapsed_ratios={k: v/after['medians'][k] for k, v in before['medians'].items()
                                if after['medians'][k] > 0})


def compare_runs(left, right, name, repeat, extrapolate=False):
    before = measure(left, name, repeat)
    after = measure(right, name, repeat, extrapolate)
    result = compare(before, after)
    if CASES[name].gpu_only:
        a, b = (next(iter(r['gpu_references'])) for r in (before, after))
        require(same_file(audit.table_path(left / a), audit.table_path(right / b)), 'Different CSF tables')
        def values(r):
            roots = r['states_Eh']
            return [r['rhf_Eh'], *roots, *audit.gaps(roots)]
        x, y = values(before['gpu_references'][a]), values(after['gpu_references'][b])
        require(len(x) == len(y) and all(abs(u-v) <= FINAL_EH for u, v in zip(x, y)),
                'Different GPU reference energies or gaps')
    for ref in before['cpu_logs']:
        require(same_file(left / ref / 'run.log', right / ref / 'run.log'),
                f'Different CPU reference logs for {ref}')
        require(same_file(audit.table_path(left / ref), audit.table_path(right / ref)),
                f'Different CSF tables for {ref}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest='command')
    generate = commands.add_parser('tpe-input')
    generate.add_argument('tables', type=Path)
    traces = commands.add_parser('tpe-check')
    traces.add_argument('before', type=Path)
    traces.add_argument('after', type=Path)
    trace = commands.add_parser('kernels')
    trace.add_argument('sqlite', type=Path)
    trace.add_argument('--match', action='append', default=[], help='Sum kernels containing this literal text')
    trace.add_argument('--launch-times', action='store_true', help='Include host and device times in a single-process trace')
    timing = commands.add_parser('compare')
    timing.add_argument('before', type=Path)
    timing.add_argument('after', type=Path)
    timing.add_argument('--cases', nargs='+', choices=CASES, required=True)
    timing.add_argument('--orbital-extrapolation', action='store_true',
                        help='Require orbital extrapolation on the candidate GPU runs only')
    timing.add_argument('--repeat', type=int, default=3)
    for cmd in (generate, traces, trace, timing):
        cmd.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.command == 'tpe-input':
        result = short_tpe(args.tables)
    elif args.command == 'tpe-check':
        left, right = check_short(args.before), check_short(args.after)
        require(all(left[k] == right[k] for k in ['threads', 'nao', 'naux', 'sources'])
                and same_file(audit.table_path(args.before), audit.table_path(args.after)),
                'Different TPE geometry, CSF tables or launch conditions')
        devices = [kernels(folder / 'profile.sqlite')['device'] for folder in (args.before, args.after)]
        require(devices[0] == devices[1], 'TPE traces recorded on different devices')
        result = dict(device=devices[0], before=left, after=right,
                      intermediate=audit.trajectory(left['steps_Eh'], right['steps_Eh']))
    elif args.command == 'kernels':
        result = kernels(args.sqlite, args.match, args.launch_times)
    else:
        require(args.repeat >= 2 and len(set(args.cases)) == len(args.cases), 'Need repeated, unique cases')
        result = {name: compare_runs(args.before, args.after, name, args.repeat, args.orbital_extrapolation)
                  for name in args.cases}
    write_report(args.out, result)


if __name__ == '__main__':
    main()
