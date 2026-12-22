#!/usr/bin/env python3
"""Require device coverage or an explicit fallback in a fixed-archive comparison."""
import argparse
import json
import math
from pathlib import Path

from bench import TOL, compare, require


def matches_saved(diffs, saved):
    """Archived comparisons predate accuracy levels and include a residual trace."""
    if 'iterations' not in saved:
        return diffs == saved
    endpoints = {k: {label: v for label, v in row.items() if label != 'accuracy'} for k, row in diffs.items()}
    return endpoints == {k: v for k, v in saved.items() if k != 'iterations'}


SECTORS = 7  # A1 with implicit aibj
FALLBACK = {'budget': 'budget', 'nocard': 'CUDA:_no_CUDA-capable_device_is_detected', 'no_cuda': 'no_cuda'}


def records(run, kind):
    return [dict(x.split('=', 1) for x in line.split()[1:])
            for line in run['paths']['gpu'] if line.startswith('CASPT2_GPU_' + kind + ' ')]


def check_df(run, verify, reuse=False, ozaki='off'):
    """Require successful Fock, factor, Gram and shared source dispatch."""
    stats = {}
    for kind, count in [('FOCK', 3), ('K2EXT', 1), ('WHITE', 1), ('OZAKI', 1)]:
        lines = records(run, kind)
        if (kind == 'WHITE' and (reuse or not verify)) or (kind == 'OZAKI' and ozaki == 'off'):
            require(not lines, 'unexpected ' + kind)
            continue
        require(len(lines) == 1, 'missing or duplicate ' + kind)
        x = lines[0]
        expected = count if verify else 0
        if kind in ('FOCK', 'K2EXT'):
            require(x['backend'] == 'cuda' and x['reason'] == 'none' and int(x['bytes']) > 0,
                    'unexpected fallback in ' + kind)
        if kind == 'FOCK':
            require(x['source'] == ('casscf' if reuse else 'host') and int(x['host_ao']) == int(not reuse),
                    'wrong DF input or retained host AO')
        if kind == 'K2EXT':
            require(x['device_factors'] == '1', 'missing device factors')
        if kind == 'OZAKI':
            require(x['mode'] == ozaki, 'wrong Ozaki mode')
            if ozaki == 'check' or x['backend'] == 'ozaki':
                require(x['backend'] == 'ozaki' and int(x['calls']) > 0 and x['reason'] == 'none',
                        'Ozaki not exercised')
                expected = 1
            else:
                require(x['backend'] == 'fp64' and x['reason'] in ('small', 'timing'), 'unexpected Ozaki fallback')
                expected = int(x['reason'] == 'timing')
        require(int(x['checked']) == expected and int(x['failed']) == 0
                and 0 <= int(x['abs_fallback']) <= expected and 0 <= float(x['max_abs']) < math.inf
                and 0 <= float(x['max_rel']) < math.inf, 'invalid ' + kind + ' audit')
        stats[kind] = {k: int(x[k]) for k in ('checked', 'failed', 'abs_fallback')}
    src = run['paths'].get('shared_source', {})
    if verify:
        require(src.get('checked') == '1' and src['failed'] == '0' and 0 <= int(src['abs_fallback']) <= 1
                and 0 <= float(src['diff']) < math.inf, 'missing shared source audit')
        stats['SOURCE'] = {k: int(src[k]) for k in ('checked', 'failed', 'abs_fallback')}
    else:
        require('seconds' in src and 0 <= float(src['seconds']) < math.inf, 'missing shared source')
    return stats


def check_extended(run, roots):
    stats = {}
    for kind in ('K2EXT', 'DENOM', 'SCHUR'):
        lines = records(run, kind)
        if kind == 'SCHUR':
            require(len(lines) == roots and {int(x['state']) for x in lines} == set(range(roots)),
                    'missing or duplicate Schur state')
            expected = SECTORS + 1  # Seven right-hand sides and the aibj recovery.
        else:
            require(len(lines) == 1, 'missing or duplicate ' + kind)
            x = lines[0]
            require(x['reason'] == 'none' and int(x['bytes']) > 0, 'unexpected fallback in ' + kind)
            if kind == 'K2EXT':
                require(x['backend'] == 'cuda' and min(int(x['pairs']), int(x['aux'])) > 0
                        and 0 <= float(x['max_rel']) < math.inf, 'invalid K2EXT coverage')
                expected = 1  # One full tensor including reciprocal blocks.
            else:
                require(int(x['dim']) > 0 and int(x['jobs']) == int(x['solved']) == 2 * roots,
                        'incomplete denominator jobs')
                expected = 4 * roots  # Overlap and projected operator for xxh and xhh.
        for x in lines:
            require(int(x['checked']) == expected and int(x['failed']) == 0
                    and 0 <= int(x['abs_fallback']) <= expected and 0 <= float(x['max_abs']) < math.inf,
                    'incomplete or failed verification for ' + kind)
        stats[kind] = {k: sum(int(x[k]) for x in lines) for k in ('checked', 'failed', 'abs_fallback')}
    return stats


def check_device(run, gram, verify, residual=False, fallback=None, extended=False):
    roots = len(run['states_Eh'])
    steps = run['paths']['gpu_steps']
    require(steps and len(steps) == len(run['iters']) == roots and min(run['iters']) > 0,
            'missing device solver coverage')
    if not fallback:
        require(steps == run['iters'], 'incomplete device solver coverage')
    elif residual and fallback == 'budget':
        # The subspace may still fit even when A1 scratch exceeds the budget.
        require(all(s in (0, n) for s, n in zip(steps, run['iters'])), 'partial device solver coverage')
    else:
        require(not any(steps), 'expected host solver')
    require(not gram or fallback not in ('nocard', 'no_cuda'), 'GPU Gram requires a visible device')
    reasons = {FALLBACK.get(fallback, 'small')}
    stats = {}
    for kind in ['RDM', 'SUBSPACE', 'RESIDUAL']:
        lines = records(run, kind)
        if kind == 'RESIDUAL':
            if not residual or fallback == 'no_cuda':
                require(not lines, 'unexpected residual path')
                continue
        key = 'bra' if kind == 'RDM' else 'state'
        require({int(x[key]) for x in lines} == set(range(roots)), 'incomplete ' + kind)
        require(kind == 'RDM' or len(lines) == roots, 'duplicate ' + kind)
        for x in lines:
            if kind == 'RDM':
                active = gram
                require(x['backend'] == ('cuda' if active else 'cpu'), 'unexpected Gram backend')
                expected = int(x['panels'])
            else:
                n = 0 if kind == 'RESIDUAL' and fallback else steps[int(x['state'])]
                require(int(x['steps']) == n, 'wrong per-state device count for ' + kind)
                active = n > 0
                # Three projections, two norms, three vectors per sector.
                expected = n * (SECTORS if kind == 'RESIDUAL' else 5 + 3 * SECTORS)
                # CPU builds omit all subspace verification counters.
                if fallback == 'no_cuda' and not x.keys() & {'checked', 'failed', 'abs_fallback', 'max_abs'}:
                    x.update(checked=0, failed=0, abs_fallback=0, max_abs=0)
            allowed = {'none'} if active else reasons
            if kind == 'RDM' and not active and not verify and fallback != 'no_cuda':
                allowed = allowed | {'small'}
            size = int(x['bytes'])
            require(x['reason'] in allowed and int(x['failed']) == 0 and (size > 0 if active else size == 0),
                    'unexpected fallback or numerical failure in ' + kind)
            require(0 <= int(x['abs_fallback']) <= int(x['checked']) and 0 <= float(x['max_abs']) < math.inf,
                    'invalid operator diagnostics')
            if verify and active:
                if kind == 'SUBSPACE' and not residual:
                    # Legacy configurations can have a different number of sectors.
                    require(int(x['checked']) >= n, 'incomplete device verification')
                else:
                    require(int(x['checked']) == expected > 0, 'incomplete device verification for ' + kind)
            else:
                require(int(x['checked']) == 0, 'unexpected device verification')
        stats[kind] = {k: sum(int(x[k]) for x in lines) for k in ('checked', 'failed', 'abs_fallback')}
    if extended:
        require(verify and residual and not fallback, '--extended requires verified resident GPU runs')
        stats.update(check_extended(run, roots))
    return stats


def check_pipeline(run, options, precision=None):
    """Check the resident solver and the requested DF route after CASSCF."""
    verify = options.get('gpu_verify', False)
    # Small Gram products can stay on the host outside verification.
    gram = verify or any(x['backend'] == 'cuda' for x in records(run, 'RDM'))
    stats = check_device(run, gram, verify, residual=True, extended=verify)
    reuse = options.get('reuse_df', False)
    if precision is None:
        # Published reports contain the old diagnostic selector.
        ozaki = options.get('ozaki', 'off')
    else:
        requests = records(run, 'REQUEST')
        iteration = {'fast': 14, 'accurate': 18, 'fp64': 0}[precision]
        require(len(requests) == 1 and int(requests[0]['moduli']) == (20 if iteration else 0)
                and int(requests[0].get('iteration_moduli', 0)) == iteration
                and int(requests[0]['df']) == int(options.get('gpu_df', False) or reuse),
                'unexpected CASPT2 precision or DF request')
        # A panelled Gram product bypasses the full-matrix candidate.
        panels = any(x.get('layout') == 'panels' for x in records(run, 'K2EXT_PLAN'))
        ozaki = 'auto' if iteration and not panels else 'off'
    if options.get('gpu_df') or reuse:
        stats.update(check_df(run, verify, reuse, ozaki))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('report', type=Path)
    ap.add_argument('--variant', default='gpu')
    ap.add_argument('--gram', nargs='*', default=[], help='cases expected to use GPU Gram')
    ap.add_argument('--fallback', choices=FALLBACK, help='expected solver fallback')
    ap.add_argument('--extended', action='store_true',
                    help='require full K2ext, denominator and Schur verification for this variant')
    args = ap.parse_args()
    data = json.loads(args.report.read_text())
    require(data['csf'] and not data['failed'] and data['tolerance_Eh'] == TOL, 'invalid report')
    require(set(args.gram) <= data['cases'].keys(), 'unknown Gram case')
    options = data['options'][args.variant]
    verify = options.get('gpu_verify', False)
    residual = options.get('gpu_residual', False)
    require(not residual or options.get('gpu_subspace'), 'gpu_residual requires gpu_subspace')
    for name, case in data['cases'].items():
        ref = case['runs'][case['reference']]
        for i in range(data['repeat']):
            tag = f'{args.variant}.{i}'
            run = case['runs'][tag]
            stats = check_device(run, name in args.gram, verify, residual, args.fallback, args.extended)
            if (options.get('gpu_df') or options.get('reuse_df')) and not args.fallback:
                stats.update(check_df(run, verify, ozaki=options.get('ozaki', 'off')))
            diffs = compare(ref, run)
            require(run['converged'] and matches_saved(diffs, case['comparisons'][tag])
                    and all(diffs[k]['accuracy'] != 'investigate' for k in ('states', 'gaps')), 'failed comparison')
            print(name, tag, sum(run['iters']), stats)


if __name__ == '__main__':
    main()
