"""Re-read immutable job records. Public results are never edited here."""
from collections import defaultdict
import csv
import json
import math
import re
from statistics import median

from .accuracy import compare, LEVELS
from .methods import casscf
from .prepare import ADAPTERS, job
from .timings import observe, require


def read(path):
    def finite(x):
        value = float(x)
        require(math.isfinite(value), f'Nonfinite value in {path}')
        return value
    return json.loads(path.read_text(), parse_float=finite, parse_constant=finite)


def audit_input(spec, plan, row, metadata):
    # Re-auditing a copied run should not require mounting the original
    # compute node's table directory. Its header was checked at preparation.
    expected = job(row['case'], plan['method'], plan['tasks'], row['backend'],
                   precision=plan['precision'], reuse_df=plan['reuse_df'])
    if plan['method'] != 'rhf' and row['driver'] != 'guga':
        for block in expected['bagel']:
            if block['title'] == 'forces':
                block = block['method'][0]
            if 'csf_table' in block:
                block['csf_table'] = metadata['table']['path']
    require(expected == spec, 'Input differs from the standard model or declared dispatch')


def parse(text, result, spec, method, folder=None):
    blocks = spec['bagel']
    require(not re.search(r'\b(?:nan|inf(?:inity)?)\b', text, re.I), 'Nonfinite output')
    require(not any(k in text for k in ('EXCEPTION', 'ERROR:', 'Convergence not reached', 'Max iteration reached')),
            'BAGEL exception or solver failure')
    casscf.rhf(text, result, blocks[1])
    if method == 'rhf':
        return
    if folder:
        guess = blocks[2]
        base = folder/'driver' if result['driver'] == 'guga' else folder
        result['active_guess'] = casscf.read_guess(base/guess['diagnostics'], result['case'], guess,
                                                   result['energies']['rhf'][0])
    if result['driver'] == 'guga':
        casscf.guga(folder/'driver', spec, result)
        return
    forces = blocks[-1]['title'] == 'forces'
    cas = blocks[-1]['method'][0] if forces else blocks[3]
    casscf.parse(text, result, cas, blocks)
    if method != 'casscf':
        ADAPTERS[method].parse(text, result, cas, blocks)
    if forces:
        casscf.response(text, result, cas, blocks)
    for values in result['energies'].values():
        require(all(math.isfinite(v) for v in values), 'Nonfinite energies')


def dispatch_errors(scope, reuse_df, fp64):
    if not reuse_df and (scope.get('CUDA_CAS_HANDOFF') or scope.get('CUDA_CAS_LEASE') or
                         any(r.get('source') == 'casscf' for r in scope.get('CASPT2_GPU_FOCK', [])) or
                         any(r.get('store') in ('device', 'cpu') for r in scope.get('NEVPT2_HANDOFF', []))):
        yield 'Unexpected DF handoff'
    if not fp64:
        return
    guarded = {'CUDA_METRIC': ('moduli',), 'CUDA_RESIDENT_SCF': ('orbital_moduli',),
               'CUDA_SCF_PRECISION': ('trials',), 'CUDA_CI_PRECISION': ('dav_trials', 'schur_trials'),
               'CUDA_CAS_OPTIONS': ('ozaki2', 'trial_fp32', 'adaptive', 'davidson', 'schur'),
               'CUDA_CAS_ADAPTIVE': ('fp32_hvp', 'fp32_vc', 'fp32_va', 'fp32_sources'),
               'CUDA_CAS_TRIAL': ('fp32',), 'CASPT2_GPU_K2EXT_PLAN': ('moduli',),
               'CASPT2_GPU_REQUEST': ('ozaki',), 'NEVPT2_GEMM': ('ozaki',)}
    if (scope.get('rhf_ozaki_moduli') or scope.get('cas_precision', 'FP64') != 'FP64' or
            any(r.get('precision') != 'fp64' for tag in ('GPU_REQUEST', 'CUDA_CAS_OPTIONS')
                for r in scope.get(tag, [])) or
            any(r.get('method') == 'ozaki2' for r in scope.get('CUDA_SCF_WHITEN', [])) or
            any(r.get(k) for tag, keys in guarded.items() for r in scope.get(tag, []) for k in keys)):
        yield 'Unexpected low-precision arithmetic'


def sample(root, plan, row):
    name, mode = row['case'], row['backend']
    folder = root/mode/f"{name}-{row['sample']}"
    result = dict(row, path=str(folder.relative_to(root)), execution='incomplete', convergence='unknown',
                  coverage={}, timing='missing', accuracy='unpaired', accepted=False, solver_errors=[])
    try:
        status = read(folder/'exit.json')
        result.update(status)
        result['execution'] = 'completed' if status['code'] == 0 else 'failed'
        if 'wall_s' in status:
            require(0 < status['wall_s'] < math.inf, 'Invalid process wall clock')
            result['timing'] = 'process_only'
        raw = folder/'run.log'
        require(status['code'] is not None, status.get('error', 'Launch failed'))
        require(raw.stat().st_size == status['log_bytes'], 'Truncated log')
        if row['driver'] == 'guga':
            raw = folder/'driver/job.log'
        text = raw.read_text(errors='replace')
        # BAGEL may catch a top-level exception and return zero, including under MPI.
        exception = re.search(r'^.*\bEXCEPTION RAISED\b.*$', text, re.M)
        if exception:
            result.update(execution='failed', execution_error=exception[0].strip())
            if 'Convergence not reached' in text or 'Max iteration reached' in text:
                result['convergence'] = 'failed'
        spec = read(folder/'input.json')
        result.update(observe(text, plan['tasks']))
        require(spec == read(root/'inputs'/f'{name}-{mode}.json'), 'Modified input')
        if row['driver'] == 'guga':
            require(spec == read(folder/'driver/full.json'), 'Modified GUGA input')
            # Driver elapsed includes compilation and lock handling. Never use it for speedups.
            result['driver_wall_s'] = result.pop('wall_s')
            result['timing'] = 'missing'
        metadata = read(folder/'metadata.json')
        audit_input(spec, plan, row, metadata)
        if exception:
            return result
        result['convergence'] = 'failed'
        parse(text, result, spec, plan['method'], folder)
        result['convergence'] = 'converged'
        if mode == 'gpu':
            result['solver_errors'].extend(dispatch_errors(result['coverage'], plan['reuse_df'],
                                                           plan['precision'] == 'fp64'))
        if not status.get('unchanged'):
            result['solver_errors'].append('Executable or CSF table changed')
        if result['execution'] == 'completed' and status.get('unchanged'):
            actual = result['coverage']['rhf'] == 'cuda'
            timers = result['stages_s']
            stages = ['METHOD: '+b['title'].upper() for b in spec['bagel']]
            if plan['method'] != 'rhf':
                stages += ['AVAS_TIMING.projection', 'CASSCF.total', 'CASSCF.micro', 'CASSCF.semi']
            if plan['method'] in ('xms-caspt2', 'mrci'):
                stages += ['MO integral evaluation', 'RDM + denominator evaluation']
                stages += (['CASPT2 energy evaluation'] if plan['method'] == 'xms-caspt2'
                           else ['MRCI energy evaluation', 'MRCI+Q energy evaluation'])
            if result['work'].get('z_stops'):
                stages += ['Z-CASSCF iterations', 'Z-CASSCF true residual audit', 'Gradient computed with']
            elif spec['bagel'][-1]['title'] == 'forces':
                stages += ['Z-CASSCF solution', 'Effective densities', 'Gradient integral contraction']
            missing = [k for k in stages if k not in timers]
            result['missing_timers'] = missing
            details = ['RHF.J', 'RHF.K', 'RHF.whitening', 'RHF.three_center', 'DIIS', 'Diag']
            if result['work'].get('z_stops'):
                details += ['Effective densities', 'Gradient integral contraction']
            if plan['method'] != 'rhf':
                details += ['AVAS_TIMING.select', 'AVAS_TIMING.rotation_checks', 'CASSCF.macro_sum',
                            'CASSCF.fci_solve', 'CASSCF.rdm', 'CASSCF.hvp', 'CASSCF.gradient']
            if plan['method'] == 'xms-caspt2':
                details += ['CASPT2_MO_PROFILE.fock', 'CASPT2_MO_PROFILE.k2ext',
                            'CASPT2_RDM_PROFILE.diagonalize', 'CASPT2.reference_rotation',
                            'CASPT2.rdm1', 'CASPT2.rdm2', 'CASPT2.rdm3', 'CASPT2.rdm4f']
            if plan['method'] == 'sc-nevpt2':
                details += ['NEVPT2.gram', *[f'NEVPT2.sector_{i}' for i in range(8)]]
            if plan['method'] == 'mrci':
                details += ['MRCI.action', 'MRCI.rdm', 'MRCI+Qrot energy evaluation']
            result['missing_details'] = [k for k in details if k not in timers]
            settings = metadata['settings']
            threads = str(plan['threads'])
            result['settings_match'] = (settings['OMP_NUM_THREADS'] == settings['MKL_NUM_THREADS'] == threads
                                        and bool(settings['CUDA_VISIBLE_DEVICES']) == (mode == 'gpu'))
            if 'device' in plan and mode == 'gpu':
                result['settings_match'] &= settings['CUDA_VISIBLE_DEVICES'] == plan['device']
            if not result['settings_match'] or (row['driver'] != 'guga' and result['threads'] != [plan['threads']]):
                result['solver_errors'].append('Unexpected host threads or device selection')
            if actual != (mode == 'gpu') and row['driver'] != 'guga':
                result['solver_errors'].append('Unexpected RHF backend')
            if row['driver'] == 'guga':
                result['timing'] = 'single_driver'
            elif not result['solver_errors']:
                result['timing'] = 'partial' if missing else 'comparable'
    except (ArithmeticError, OSError, ValueError, TypeError, KeyError, IndexError, StopIteration) as exc:
        result['solver_errors'].append(str(exc) or type(exc).__name__)
    return result


def summarize(samples):
    by_case = defaultdict(list)
    for row in samples:
        by_case[row['case']].append(row)
    differences = []
    groups = {}
    for case, rows in by_case.items():
        good = [r for r in rows if r['execution'] == 'completed' and r['convergence'] == 'converged'
                and not r['solver_errors']]
        group = {}
        if good:
            reference = next((r for r in good if r['backend'] == 'cpu'), good[0])
            reference['accuracy'] = 'reference' if len(good) > 1 else 'unpaired'
            for row in good:
                if row is reference:
                    continue
                try:
                    diffs = list(compare(reference, row))
                except (ArithmeticError, ValueError) as exc:
                    row['accuracy'] = 'unavailable'
                    row['solver_errors'].append(str(exc))
                    continue
                row['accuracy'] = max((d['accuracy'] for d in diffs), key=LEVELS.index)
                differences.extend(dict(case=case, reference=reference['path'], sample=row['path'], **d) for d in diffs)
        for row in rows:
            checks = row.get('operator_checks', [])
            row['operator_accuracy'] = max((item['accuracy'] for item in checks),
                                           key=LEVELS.index, default='unpaired')
            for item in checks:
                differences.append(dict(case=case, reference='fixed_input', sample=row['path'], stage='operator', **item))
        for mode in ('cpu', 'gpu'):
            selected = [r for r in good if r['backend'] == mode and not r['solver_errors'] and
                        r['timing'] in ('comparable', 'partial', 'single_driver')]
            if selected:
                stage_samples = defaultdict(list)
                for row in selected:
                    for stage, values in row['stages_s'].items():
                        if len(values) == 1:
                            stage_samples[stage].append(values[0])
                group[mode] = dict(n=len(selected), median_wall_s=median(r['wall_s'] for r in selected),
                                   median_stages_s={k: median(v) for k,v in stage_samples.items()
                                                    if len(v) == len(selected)})
        # Partial stage breakdowns still provide valid process wall clocks.
        if 'cpu' in group and 'gpu' in group:
            group['speedup'] = group['cpu']['median_wall_s'] / group['gpu']['median_wall_s']
        groups[case] = group
    return groups, differences


def csv_file(path, columns, rows):
    with path.open('w', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=columns)
        out.writeheader()
        out.writerows(rows)


def audit(root):
    plan = read(root/'plan.json')
    samples = [sample(root, plan, row) for row in plan['jobs']]
    require(samples, 'Empty run plan')
    groups, differences = summarize(samples)
    summary = dict(plan=plan, cases=groups, samples=samples)
    columns = ['case', 'reference', 'sample', 'stage', 'item', 'error', 'target', 'ratio', 'accuracy', 'phase']
    csv_file(root/'differences.csv', columns, differences)
    timing_rows = []
    for row in samples:
        for stage, values in dict(row.get('stages_s', {}), process=[row.get('wall_s')]).items():
            for i, val in enumerate(values):
                timing_rows.append(dict(sample=row['path'], stage=stage, occurrence=i+1, seconds=val,
                                        timing=row['timing'], execution=row['execution'],
                                        upper_bound_s=row.get('upper_bounds_s', {}).get(stage) if val == 0 else None))
    csv_file(root/'timings.csv', ['sample', 'stage', 'occurrence', 'seconds', 'upper_bound_s',
                                 'timing', 'execution'], timing_rows)
    (root/'summary.json').write_text(json.dumps(summary, allow_nan=False, ensure_ascii=False, indent=2)+'\n')
    return summary


def report(path, display):
    roots = [path] if (path/'plan.json').is_file() else sorted(p.parent for p in path.glob('*/plan.json'))
    require(roots, f'No run plans under {path}')
    failed = False
    for root in roots:
        summary = audit(root)
        print(root/'summary.json')
        for row in summary['samples']:
            print(row['path'], row['execution'], row['convergence'], row['accuracy'], row['timing'],
                  'operators=' + row['operator_accuracy'],
                  *row['solver_errors'], row.get('execution_error', ''))
            failed |= (bool(row['solver_errors']) or row['execution'] != 'completed' or
                       'investigate' in (row['accuracy'], row['operator_accuracy']))
        if display:
            for name, group in summary['cases'].items():
                print(name, *(f"{k} n={v['n']} median={v['median_wall_s']:.6f}s" for k, v in group.items()
                              if isinstance(v, dict)),
                      f"speedup={group['speedup']:.3f}" if 'speedup' in group else '')
    return int(failed)
