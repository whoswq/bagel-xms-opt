#!/usr/bin/env python3
"""Audit the standard CASSCF suite, archived cases or an explicitly named long run."""
import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import re
import struct
import sys
from statistics import median

from settings import (CASES, DPP16, FINAL_EH, FIXED_TOL, HERE, HISTORICAL_CASES, OPT_IN_CASES, STEP_ABS_EH,
                      STEP_REL, file_record, job, require, same_file, template, write_report)
from tools.gpu.bench.accuracy import LEVELS, measure
from tools.gpu.bench.methods.casscf import read_guess


def one(pattern, text):
    rows = re.findall(pattern, text, re.M)
    require(len(rows) == 1, f'Expected one {pattern}, got {len(rows)}')
    return rows[0]


def vector(raw, n):
    values = list(map(float, raw.split()))
    require(len(values) == n and all(map(math.isfinite, values)), 'Invalid state energies')
    return values


def gaps(values):
    return [b - a for a, b in combinations(values, 2)]


def quantities(run):
    yield 'rhf', 'RHF', run['rhf_Eh']
    for i, energy in enumerate(run['states_Eh']):
        yield 'states', f'E{i}', energy
    for i, j in combinations(range(len(run['states_Eh'])), 2):
        yield 'gaps', f'E{j}-E{i}', run['states_Eh'][j] - run['states_Eh'][i]


def trajectory(cpu, gpu):
    # Both trajectories have already had their converged endpoints removed.
    common = sorted(cpu.keys() & gpu.keys())
    result = {}
    for key, project in [('states', list), ('gaps', gaps)]:
        peak, flagged, fallback = 0., [], 0
        for i in common:
            over = False
            for a, b in zip(project(cpu[i]), project(gpu[i]), strict=True):
                error = abs(a - b)
                peak = max(peak, error)
                relative = STEP_REL * max(abs(a), abs(b))
                over |= error > max(STEP_ABS_EH, relative)
                fallback += relative < error <= STEP_ABS_EH
            if over:
                flagged.append(i)
        result[key] = dict(common_steps=len(common), max_abs_Eh=peak,
                           steps_over=len(flagged), indices=flagged, abs_fallback=fallback)
    return result


def table_path(folder):
    return Path(json.loads((folder / 'input.json').read_text())['bagel'][-1]['csf_table'])


def read_run(folder, name, gpu, extrapolate=False, *, post_casscf=None, adaptive_fci=False, precision=None):
    meta = json.loads((folder / 'metadata.json').read_text())
    end = json.loads((folder / 'exit.json').read_text())
    times = (folder / 'time.txt').read_text().split()
    require(end['code'] == 0 and len(times) == 5 and times[-1] == '0' and 0 < float(times[0]) < math.inf,
            'Process failed or invalid wall time')
    inp = folder / 'input.json'
    legacy = 'binary' not in meta
    if not legacy:
        require(end['log_bytes'] == (folder / 'run.log').stat().st_size, 'Truncated log')
        require(meta['binary']['bytes'] > 0 and meta['binary']['name'], 'Missing executable record')
    else:
        require('binary_sha256' in meta, 'Unknown metadata format')
        meta = {k: v for k, v in meta.items() if not k.endswith('_sha256')}
        meta['legacy'] = True
    spec = json.loads(inp.read_text())
    require(isinstance(spec, dict) and 'bagel' in spec, 'Missing job specification')
    if post_casscf is not None:
        require(spec['bagel'] and spec['bagel'].pop() == post_casscf, 'Unexpected post-CASSCF job')
    mol, hf, guess, cas = spec['bagel']
    table = Path(cas['csf_table'])
    cas['csf_table'] = table.name
    expected = template(name, gpu, extrapolate)
    if gpu and precision is not None:
        expected['bagel'][0]['gpu']['precision'] = precision
    if adaptive_fci:
        expected['bagel'][-1]['casscf_opt']['adaptive_fci_thresh'] = True
    require(spec == expected, 'Job differs from current benchmark input')
    require(job(name, gpu, table.parent)['bagel'][-1]['csf_table'] == str(table.resolve()), 'Unexpected table')
    if not legacy:
        require(file_record(table) == meta['table'], 'Changed CSF table')
    log = (folder / 'run.log').read_text()
    if gpu and precision is not None:
        require(one(r'^\s*GPU_REQUEST .*?precision=(\S+)', log) == precision, 'Unexpected GPU precision')
    require('EXCEPTION' not in log and 'Convergence not reached' not in log
            and 'SCF iteration converged.' in log and 'Second-order optimization converged.' in log,
            'RHF or CASSCF did not converge')
    threads = int(one(r'using (\d+) threads per process', log))
    env = meta['settings']
    require(threads == len(meta['cpus']) == int(env['OMP_NUM_THREADS']) == int(env['MKL_NUM_THREADS'])
            and ('CUDA DF-RHF device=0' in log) == ('CUDA_CASSCF energies' in log) == gpu
            and ('CPU RHF compensated DF reference' in log) != gpu and bool(meta.get('gpu')) == gpu
            and (env['CUDA_VISIBLE_DEVICES'].isdecimal() if gpu else env['CUDA_VISIBLE_DEVICES'] == ''),
            'Wrong backend or thread count')
    e, err, it = one(r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)', log)
    require(math.isfinite(float(e)) and 0 <= float(err) < hf['thresh']
            and 0 < int(it) <= hf['maxiter'], 'RHF residual or iteration limit')
    initial = read_guess(folder / guess['diagnostics'], name, guess, float(e))
    n = cas['nstate']
    last, grad, roots = one(r'^CAS_FINAL (\d+) (\S+) (.*)$', log)
    states = vector(roots, n)
    require(all(map(math.isfinite, gaps(states))), 'Nonfinite gap')
    profile = one(r'\[CASOPT_PROF\] (.*)$', log)
    macros, micros = map(int, one(r'macros=(\d+) micros=(\d+)', profile))
    require(macros == int(last) + 1 <= cas['maxiter'] and 0 <= float(grad) < cas['thresh'],
            'Orbital residual or macro limit')
    ci = re.findall(r'NATIVE_CSF_FCI_DONE roots=(\d+) iterations=(\d+) true_max_rms=(\S+) threshold=(\S+)', log)
    limits = (cas['thresh_fci'], min(cas['thresh_fci'], max(1.e-12, .05 * cas['thresh'])))
    def threshold_ok(t):
        return t in limits or (adaptive_fci and limits[0] < t <= 1.e-6)

    require(len(ci) >= macros and float(ci[0][-1]) == float(ci[-1][-1]) == limits[0]
            and all(int(num) == n and int(its) <= cas['maxiter_fci'] and 0 <= float(rms) <= float(t)
                    and threshold_ok(float(t)) for num, its, rms, t in ci), 'CI residual or iteration limit')
    if adaptive_fci:
        require('adaptive_fci_thresh=on' in log and len(ci) > macros and float(ci[-2][-1]) <= limits[0],
                'Adaptive CI requires a strict final macro and semicanonical solve')
    frames = re.findall(r'^STEP_RESULT (\d+) (.*)$', log, re.M)
    steps = {int(i): vector(row, n) for i, row in frames}
    extrapolations = [int(i) for i in re.findall(r'CASOPT_ORBITAL_EXTRAPOLATION macro=(\d+)', log)]
    require(extrapolate or not extrapolations, 'Unexpected extrapolated step')
    rejected = log.count('CASOPT trust-region rejected step')
    require(len(steps) == len(frames) == macros - rejected and list(steps) == sorted(steps)
            and all(all(map(math.isfinite, gaps(values))) for values in steps.values())
            and min(steps) == 0 and max(steps) == int(last) and steps.pop(int(last)) == states,
            'Incomplete macro trajectory or wrong final states')
    # A small or inverted adjacent gap warrants inspection. Energy ordering
    # alone cannot establish the identity of states across geometries.
    trajectory_frames = [*steps.values(), states]
    minimum_gap = min((b-a for row in trajectory_frames for a, b in zip(row, row[1:])), default=None)
    rms, ci_rms = map(float, one(rf'^STEP_RMS {last} (\S+) (\S+)$', log))
    require(rms == float(grad) and 0 <= ci_rms <= limits[0], 'Final macro residuals invalid')
    stages = {key: float(v) for key, v in re.findall(r'(\w+)=([\d.]+)s', profile)}
    require({'fci_xform', 'fci_rdm', 'fock_q', 'denom', 'micro', 'upd', 'semi'} <= stages.keys()
            and all(0 <= t < math.inf for t in stages.values()), 'Missing stage timing')
    clocks = {k.lower() + '_s': float(one(rf'METHOD: {k}\s+(\S+)', log))
              for k in ('MOLECULE', 'HF', 'ACTIVE_GUESS', 'CASSCF')}
    require(all(0 <= t < math.inf for t in clocks.values()), 'Invalid method timing')
    nao = int(one(r'Number of basis functions:\s*(\d+)', log))
    if gpu:
        n_gpu, naux = map(int, one(r'CUDA DF-RHF device=0 n=(\d+) aux=(\d+)', log))
        require(nao == n_gpu, 'GPU AO dimension mismatch')
    else:
        naux = int(one(r'Number of auxiliary basis functions:\s*(\d+)', log))
    require(nao > 0 and naux > 0, 'Empty orbital or auxiliary basis')
    run = dict(metadata=meta, wall_s=float(times[0]), threads=threads,
               orbital_extrapolation=extrapolate, extrapolated_steps=len(extrapolations),
               extrapolated_macros=extrapolations, minimum_adjacent_gap_Eh=minimum_gap,
               nao=nao, naux=naux, rhf_steps=int(it),
               rhf_Eh=float(e), rhf_rms=float(err), guess=initial, macros=macros, micros=micros,
               rejected=rejected, states_Eh=states, gaps_Eh=gaps(states), orbital_rms=rms,
               ci_rms=ci_rms, final_ci_rms=float(ci[-1][2]), max_ci_steps=max(int(row[1]) for row in ci),
               tightest_ci_threshold=min(float(row[3]) for row in ci), stages_s=stages, **clocks)
    if gpu:
        require(vector(one(r'CUDA_CASSCF energies (.*)$', log), n) == states
                and 'CUDA_RESIDENT_SCF' in log and ' match=0' not in log, 'GPU results invalid')
        ns, solves = map(int, one(r'CUDA_CI rows=\d+ states=(\d+) solves=(\d+)', log))
        require(ns == n and solves > 0 and int(one(r'CUDA_CAS_HESSIAN steps=(\d+)', log)) == micros,
                'Missing GPU CI or Hessian work')
        if CASES[name].wide_ci:
            roots, tile = one(r'^\s*WIDE_SIGMA .*roots=(\d+) tile=(\d+)\b', log)
            require(int(roots) == n and int(tile) == 1 and 'using host CI' not in log,
                    'Expected per-root GPU CI without host fallback')
            run['ci_workspace'] = 'per-root'
        # A downstream consumer can require host DF. A run with no raw
        # transformations then has no raw ERI candidate to verify. Keep
        # standalone acceptance strict and record the missing coverage.
        if post_casscf is not None and 'CUDA_CAS_ERI' not in log:
            hits = one(r'CUDA_CAS_RAW_HITS (\d+) rotations=(\d+) core=\d+ eri=(\d+) ', log)
            require(hits == ('0', '0', '0'), 'Missing ERI audit on raw DF route')
            run['eri'] = None
            return run, steps
        # raw_methods.cuh checks the complete active tensor in the Frobenius norm.
        checked, norm, fallback, failed = one(
            r'CUDA_CAS_ERI checked=(\d+) .*norm_error=(\S+) abs_fallback=([01]) failed=([01])', log)
        require(int(checked) == guess['nact'] ** 4 and 0 <= float(norm) < math.inf,
                'Missing or invalid ERI norm')
        run['eri'] = dict(elements=int(checked), norm_error=float(norm),
                          abs_fallback=int(fallback), failed=int(failed))
        target = re.search(r'CUDA_CAS_ERI [^\n]* target=(\S+)', log)
        if target:
            score = measure(float(norm), float(target[1]))
            run['eri'].update(score, guard_failed=int(failed), failed=int(score['ratio'] > 1))
    return run, steps


def compare(reference, gpu, n, *, gpu_only=False):
    """One check per RHF, requested state and unordered gap, even for invalid runs."""
    absent = dict(rhf_Eh=None, states_Eh=[0.] * n)
    rows = []
    for result in (reference, gpu):
        if result is not None:
            require(len(result['states_Eh']) == n and all(math.isfinite(v) for _, _, v in quantities(result)),
                    'Missing or nonfinite energy')
    for left, right in zip(quantities(reference or absent), quantities(gpu or absent), strict=True):
        group, label, a = left
        b = right[-1]
        require(left[:2] == right[:2], 'Different root counts')
        error = b - a if reference and gpu else None
        require(error is None or math.isfinite(error), 'Nonfinite energy difference')
        row = dict(group=group, quantity=label, cpu_Eh=a if reference and not gpu_only else None,
                   gpu_Eh=b if gpu else None, gpu_minus_cpu_Eh=None if gpu_only else error,
                   failed=int(error is None or abs(error) > FINAL_EH))
        if gpu_only:
            row.update(gpu_reference_Eh=a if reference else None, gpu_minus_reference_Eh=error)
        rows.append(row)
    return rows


def summarize(samples):
    totals = {}
    for key in ('rhf', 'states', 'gaps'):
        items = [r for r in samples if r['group'] == key]
        values = (r.get('gpu_minus_reference_Eh', r['gpu_minus_cpu_Eh']) for r in items)
        errors = [abs(v) for v in values if v is not None]
        totals[key] = dict(count=len(items), failed=sum(r['failed'] for r in items), abs_fallback=0,
                           missing=len(items)-len(errors), max_error_Eh=max(errors, default=None),
                           accuracy=measure(max(errors), FINAL_EH)['accuracy'] if errors else 'unpaired')
    return totals


def case_report(root, name, minimum, extrapolation=None, *, adaptive_gpu=False, compare_steps=False):
    profile = CASES[name]
    n = template(name)['bagel'][-1]['nstate']
    runs, invalid, differences = {}, {}, []

    def load(tag, gpu):
        folder = root / tag
        if not (folder / 'exit.json').is_file():
            invalid[tag] = 'unfinished' if folder.is_dir() else 'missing'
            return None, {}
        try:
            enabled = extrapolation == 'both' or (gpu and extrapolation == 'gpu')
            run, frames = read_run(folder, name, gpu, enabled, adaptive_fci=gpu and adaptive_gpu)
            runs[tag] = run
            return run, frames
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, struct.error) as error:
            invalid[tag] = str(error)
            return None, {}

    # Choose references before computing differences. A GPU-only case never reads CPU logs.
    comparison = 'gpu_vs_gpu' if profile.gpu_only else 'cpu_vs_gpu'
    references = {}
    if not profile.gpu_only:
        primary = name + '-cpu'
        references[primary] = load(primary, False)
        for path in sorted(root.glob(primary + '-*')):
            count = path.name[len(primary)+1:]
            require(re.fullmatch(r'[1-9]\d*', count), f'Invalid CPU sample name {path.name}')
            cpu, frames = load(path.name, False)
            if cpu and cpu['threads'] != int(count):
                invalid[path.name] = 'CPU thread count differs from sample name'
                cpu = None
            references[path.name] = cpu, frames
    prefix = name + '-gpu-'
    ids = []
    for path in root.glob(prefix + '*'):
        suffix = path.name[len(prefix):]
        require(re.fullmatch(r'[1-9]\d*', suffix), f'Invalid GPU sample name {path.name}')
        ids.append(int(suffix))
    # Never drop a slow sample, a failed attempt or an interior hole.
    requested = max([minimum, *ids])
    tags = (prefix + str(i) for i in range(1, requested + 1))
    gpu_runs = {tag: load(tag, True) for tag in tags}
    samples = [run for run, _ in gpu_runs.values() if run]
    if profile.gpu_only:
        for tag, (run, frames) in gpu_runs.items():
            # Older probes stored only an opaque backend check. Reproduce their
            # reference selection, but retain all current finite endpoints.
            if run and ('accuracy' in run['eri'] or not run['eri']['failed']):
                references[tag] = run, frames
                break
    official = list(references)
    if not profile.gpu_only and profile.reference_threads is not None:
        threads = profile.reference_threads
        official = [tag for tag, (cpu, _) in references.items() if cpu and cpu['threads'] == threads]
        required = f'{primary}-{threads}'
        if required in references and required not in official:
            official.append(required)
        if not official:
            # Never fall back to a different thread count when a reference is missing.
            references[required] = (None, {})
            invalid[required] = 'missing'
            official.append(required)
    diagnostics = [tag for tag in references if tag not in official]
    for tag, (gpu, steps) in gpu_runs.items():
        if tag in references:
            continue
        for reference, (baseline, ref_steps) in references.items():
            matched = gpu
            if baseline and gpu:
                if (not same_file(table_path(root / reference), table_path(root / tag))
                        or baseline['nao'] != gpu['nao'] or baseline['naux'] != gpu['naux']
                        or baseline['guess']['external'] != gpu['guess']['external']):
                    invalid[tag if profile.gpu_only else reference] = 'Basis or CSF table mismatch'
                    matched = None
                elif compare_steps:
                    gpu.setdefault('intermediate', {})[reference] = trajectory(ref_steps, steps)
            role = 'acceptance' if reference in official else 'diagnostic'
            differences.extend(dict(run=tag, reference=reference, role=role, comparison=comparison, **row)
                               for row in compare(baseline, matched, n, gpu_only=profile.gpu_only))
    checks = summarize([row for row in differences if row['role'] == 'acceptance'])
    per_reference = {ref: summarize([row for row in differences if row['reference'] == ref])
                     for ref in official + diagnostics}
    cpu_complete = None if profile.gpu_only else all(references[ref][0] for ref in official)
    diagnostic_invalid = {ref: invalid.pop(ref) for ref in diagnostics if ref in invalid}
    checks['eri'] = dict(count=requested,
                         failed=sum(r['eri']['failed'] for r in samples),
                         abs_fallback=sum(r['eri']['abs_fallback'] for r in samples))
    missing = checks['eri']['count'] - len(samples)
    checks['eri']['missing'] = missing
    checks['eri']['failed'] += missing
    clocks = {}
    for key in ('wall_s', 'hf_s', 'casscf_s', 'active_guess_s'):
        times = [s[key] for s in samples]
        if times:
            clocks[key] = dict(median=median(times), minimum=min(times), maximum=max(times))

    steps = sorted({(s['rhf_steps'], s['macros'], s['micros'], s['rejected']) for s in samples})
    hardware = [s['metadata'] for s in samples]
    same_profile = bool(samples) and all(v == hardware[0] for v in hardware)
    legacy = any(run['metadata'].get('legacy') for run in samples + [runs[r] for r in official if r in runs])
    enough_samples = len(samples) >= (2 if profile.gpu_only else 1)
    complete = enough_samples and not invalid
    accuracy_ok = complete and all(c['failed'] == 0 for c in checks.values())
    peak = max(checks[k]['max_error_Eh'] or 0. for k in ('rhf', 'states', 'gaps'))
    accuracy = measure(peak, FINAL_EH)['accuracy'] if complete else 'unpaired'
    if complete:
        accuracy = max([accuracy] + [s['eri'].get('accuracy', 'within_target') for s in samples],
                       key=LEVELS.index)
    ready = (complete and not legacy and same_profile and samples[0]['threads'] == profile.threads
             and len(samples) >= profile.repeats)
    failures = ['GPU 重复能量超限' if profile.gpu_only else f"{runs[ref]['threads']} 线程 CPU 能量超限"
                for ref, groups in per_reference.items()
                if ref in official and any(c['failed'] > c['missing'] for c in groups.values())]
    if checks['eri']['failed'] > missing:
        failures.append('积分张量超限')
    if any(message not in ('missing', 'unfinished') for message in invalid.values()):
        status = '运行或核验失败'
    elif failures:
        status = '、'.join(failures + (['CPU 缺测'] if cpu_complete is False else []))
    elif not samples:
        status = 'GPU 缺测'
    elif not enough_samples:
        status = '缺少 GPU 重复性对照'
    elif cpu_complete is False:
        status = 'CPU 缺测'
    elif not same_profile or samples[0]['threads'] != profile.threads:
        status = 'GPU 运行条件不一致'
    elif invalid or len(samples) < profile.repeats:
        status = '复测未齐'
    elif len(steps) != 1:
        status = '步数不一致'
    elif legacy:
        status = '历史样本缺少可复核的程序记录'
    else:
        status = 'GPU 重复性通过' if profile.gpu_only else '通过'
    return dict(status=status, energy_atol_Eh=FINAL_EH, accuracy_ok=accuracy_ok,
                accuracy=accuracy, accepted=False, complete=complete,
                gpu_only=profile.gpu_only, comparison=comparison,
                cpu_status='开销过高，未测' if profile.gpu_only else ('已测' if cpu_complete else '缺测'),
                fixed_tol=FIXED_TOL,
                performance_ready=ready, invalid=invalid,
                acceptance_references=official, diagnostic_references=diagnostics,
                diagnostic_invalid=diagnostic_invalid,
                cpu_complete=cpu_complete, references=per_reference, gpu_complete=len(samples), gpu_started=len(ids),
                gpu_steps=steps, checks=checks, gpu_timing_s=clocks, runs=runs), differences


def table(reports):
    modes = {r.get('gpu_only', False) for r in reports.values()}
    comparison = ' 或 '.join(label for gpu, label in ((False, 'CPU/GPU'), (True, 'GPU/GPU')) if gpu in modes)
    rows = ['| 体系与输入 | 方法与基组<br>AO / 辅助函数 | CPU 线程数 / 总耗时（s） | GPU 主机线程<br>完成 / 计划 | '
            'GPU 步数<br>RHF / 宏步 / 微步 | GPU 耗时（s）<br>RHF / 初猜 / CASSCF / 总计 | '
            f'GPU 终值（Hartree）<br>RHF、S₀ 起各态 | {comparison} 最大绝对误差（Hartree）<br>RHF / 各态 / 能隙 | 验收 |',
            '|---|---|---:|---:|---|---|---:|---|---|']
    for name, report in reports.items():
        p = CASES[name]
        mol, _, guess, cas = template(name)['bagel']
        model = f"SA{cas['nstate']}-CAS({guess['nelec']},{guess['nact']})"
        basis = mol['basis'].replace('pvdz', 'pVDZ').replace('pvtz', 'pVTZ')
        steps = ', '.join('/'.join(map(str, s[:3])) for s in report['gpu_steps']) or '—'
        gpu_only = report.get('gpu_only', False)
        cpu_times = [report['cpu_status']] if gpu_only else []
        errors = []
        for ref, groups in report['references'].items():
            label = '（诊断）' if ref in report['diagnostic_references'] else ''
            if not gpu_only:
                cpu = report['runs'].get(ref)
                cpu_times.append((f"{cpu['threads']} / {cpu['wall_s']:.2f}" if cpu else '—') + label)
            maxima = (groups[k]['max_error_Eh'] for k in ('rhf', 'states', 'gaps'))
            errors.append(' / '.join(f'{v:.3e}' if v is not None else '—' for v in maxima) + label)
        if gpu_only:
            errors = ['GPU/GPU', *errors] if errors else ['GPU/GPU', '—']
        samples = [r for tag, r in report['runs'].items() if '-gpu-' in tag]
        gpu_threads = sorted({r['threads'] for r in samples})
        threads = ', '.join(map(str, gpu_threads)) or f'{p.threads}（计划）'
        times = report['gpu_timing_s']
        gpu_time = ' / '.join(f"{times[k]['median']:.3f}" if times[k]['median'] else '&lt;0.005' for k in
                              ('hf_s', 'active_guess_s', 'casscf_s', 'wall_s')) if times else '—'
        displayed = (report['runs'].get(next(iter(report['references']), None)) if gpu_only
                     else next(iter(samples), None))
        energies = '<br>'.join(f'{e:.12f}' for group, _, e in quantities(displayed)
                              if group != 'gaps') if displayed else '—'
        example = next(iter(report['runs'].values()), None)
        size = f"<br>{example['nao']} / {example['naux']}" if example else ''
        rows.append(f"| {p.label} (`examples/gpu/{name}/input.json`) | {model}<br>{basis}{size} | {'<br>'.join(cpu_times)} | "
                    f"{threads}<br>{report['gpu_complete']} / {p.repeats} | {steps} | {gpu_time} | {energies} | "
                    f"{'<br>'.join(errors)} | {report['status']} |")
    return '\n'.join(rows)


def audit(root, out, names, repeat=None, extrapolation=None):
    require(root.is_dir() and names and len(set(names)) == len(names), 'Invalid run directory or selection')
    reports, differences = {}, []
    for name in names:
        reports[name], rows = case_report(root, name, repeat or CASES[name].repeats, extrapolation)
        differences.extend(dict(row, cpu_status=reports[name]['cpu_status']) for row in rows)
    out.mkdir(parents=True)
    write_report(out / 'results.json', reports)
    with (out / 'timing.csv').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        keys = ('threads', 'nao', 'naux', 'rhf_steps', 'macros', 'micros', 'rejected', 'max_ci_steps',
                'tightest_ci_threshold', 'wall_s', 'molecule_s', 'hf_s', 'active_guess_s', 'casscf_s',
                'rhf_rms', 'orbital_rms', 'ci_rms', 'final_ci_rms', 'rhf_Eh')
        width = max(template(name)['bagel'][-1]['nstate'] for name in names)
        writer.writerow(['run', 'role', 'comparison', 'cpu_status', *keys, *(f'E{i}_Eh' for i in range(width))])
        for report in reports.values():
            for tag, r in report['runs'].items():
                energies = r['states_Eh']
                role = 'diagnostic' if tag in report['diagnostic_references'] else 'acceptance'
                writer.writerow([tag, role, report['comparison'], report['cpu_status'], *(r[k] for k in keys),
                                 *energies, *([''] * (width-len(energies)))])
    with (out / 'differences.csv').open('x', newline='') as f:
        # A single GPU sample has no independent comparison. Still write a valid CSV header.
        columns = ['run', 'reference', 'role', 'comparison', 'cpu_status', 'group', 'quantity', 'cpu_Eh',
                   'gpu_Eh', 'gpu_minus_cpu_Eh', 'gpu_reference_Eh', 'gpu_minus_reference_Eh', 'failed']
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(differences)
    return reports


def audit_dpp16(root, out, reference):
    """Compare two converged GPU jobs. Preserve individual states and gaps as diagnostics."""
    sys.path.insert(0, str(DPP16))
    try:
        from analyze_full import collect, trajectory as read_trajectory
    finally:
        sys.path.pop(0)

    out.mkdir(parents=True)
    if (root / 'job.log').is_file():
        collect(root, out / 'logs')
        root = out / 'logs'
    require(json.loads((root / 'input.json').read_text()) ==
            json.loads((reference / 'input.json').read_text()), 'Different dpp16 input')

    def read(folder):
        run = read_trajectory(folder)
        require(run['converged'], 'Incomplete dpp16 trajectory')
        steps = run['steps']
        states = steps[-1]['ci']['energies_Eh']
        item = {key: run[key] for key in ('rhf_Eh', 'solves', 'micro', 'rejected', 'rdm_checks',
                                         'casscf_s', 'wall_s', 'device_sample_GiB', 'scope_peak_bytes')}
        item.update(states_Eh=states, mean_Eh=math.fsum(states)/5, orbital_rms=steps[-1]['grad'],
                    ci_rms=steps[-1]['ci']['rms'])
        return item

    baseline = read(reference)
    sample = read(root)
    checks = summarize(compare(baseline, sample, 5))
    error = abs(sample['mean_Eh'] - baseline['mean_Eh'])
    mean = dict(count=1, failed=int(error > FINAL_EH), abs_fallback=0, max_error_Eh=error)
    peak = max(error, *(r['max_error_Eh'] for r in checks.values()))
    accuracy = measure(peak, FINAL_EH)['accuracy']
    return dict(reference_gpu=baseline, sample_gpu=sample, tolerance_Eh=FINAL_EH,
                checks=dict(checks, state_average=mean), accepted=False,
                accuracy=accuracy, accuracy_ok=accuracy == 'within_target')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--cases', choices=(*CASES, *OPT_IN_CASES), nargs='+',
                           help='Defaults to the standard suite. Use dpp16 alone for a raw or compact GUGA job.')
    selection.add_argument('--historical-eight', action='store_true',
                           help='Recheck the original eight-case archive without requiring the later GPU workspace')
    p.add_argument('--repeat', type=int, help='Minimum requested number of GPU samples for diagnostics')
    p.add_argument('--reference', type=Path, help='Explicit compact GUGA reference archive')
    p.add_argument('--orbital-extrapolation', choices=['gpu', 'both'],
                   help='Require extrapolation on GPU only or on both backends')
    args = p.parse_args()
    if args.repeat is not None and args.repeat < 1:
        p.error('Use positive counts.')
    if OPT_IN_CASES.keys() & set(args.cases or ()):
        if args.cases != ['dpp16'] or args.orbital_extrapolation or args.repeat not in (None, 1):
            p.error('Audit dpp16 alone, one GPU run at a time, without extrapolation')
        if not args.reference:
            p.error('Provide an explicit --reference archive for dpp16')
        report = audit_dpp16(args.root, args.out, args.reference)
        write_report(args.out / 'results.json', {'dpp16': report})
        print('dpp16', report['accuracy'], report['checks'])
        return int(report['accuracy'] == 'investigate')
    names = args.cases or list(HISTORICAL_CASES)
    reports = audit(args.root, args.out, names, args.repeat, args.orbital_extrapolation)
    print(table(reports))
    if any(not r['complete'] or r['accuracy'] == 'investigate' for r in reports.values()):
        return 1
    return 0 if all(r['performance_ready'] for r in reports.values()) else 2


if __name__ == '__main__':
    from tools.gpu.bench.compat import forward
    forward('casscf')
    raise SystemExit(main())
