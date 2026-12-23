"""Re-read immutable job records. Public results are never edited here."""
from collections import defaultdict
from copy import deepcopy
import csv
import json
import math
import re
from statistics import median

from .accuracy import compare, LEVELS
from .methods import casscf
from .prepare import ADAPTERS, PRECISION_SCHEMA, job
from .timings import observe, require


def read(path):
    def finite(x):
        value = float(x)
        require(math.isfinite(value), f'Nonfinite value in {path}')
        return value
    return json.loads(path.read_text(), parse_float=finite, parse_constant=finite)


def archived_input(spec, plan):
    """Read pre-profile metadata without exposing the archived switches to prepare or run."""
    old = plan['precision']
    fixed = re.fullmatch(r'ozaki(14|18)(?:/(14|18)/(14|18)|-(?:cas)?iter14)?', old)
    require(old in ('fast', 'fp64') or (fixed and (not old.endswith('iter14') or fixed[1] == '18')),
            'Unknown archived precision')
    # Only compare the static model after verifying the old controls. Never
    # use a modified input for launching a job or interpreting its results.
    spec = deepcopy(spec)
    blocks = spec['bagel']
    gpu = blocks[0].get('gpu')
    if gpu is None:
        return spec
    require(gpu.pop('reference_metric') is (old != 'fp64'), 'Wrong archived metric option')
    if old == 'fp64':
        require(gpu['precision'] == 'fp64', 'Wrong archived FP64 request')
    else:
        setup = int(fixed[1]) if fixed else 20
        require(gpu.pop('ozaki2') is True and gpu.pop('ozaki2_metric_moduli') == setup and
                gpu.pop('ozaki2_exchange_moduli') == setup and 'precision' not in gpu,
                'Wrong archived metric or exchange moduli')
        gpu['precision'] = 'fast'
    if fixed:
        require(gpu.pop('ozaki2_fixed_moduli') == setup, 'Wrong archived setup moduli')
        if old.endswith('-iter14'):
            require(gpu.pop('iteration_moduli') == 14, 'Wrong archived iteration moduli')
    if plan['method'] == 'rhf':
        return spec
    final = blocks[-1]
    nested = final['title'] == 'forces'
    cas = final['method'][0] if nested else blocks[3]
    if fixed:
        orbital, response = int(fixed[2] or setup), int(fixed[3] or setup)
        options = cas['casscf_opt'].get('gpu', {})
        if old.endswith('-casiter14'):
            require(options.pop('iteration_moduli') == 14, 'Wrong archived CASSCF iteration moduli')
        if setup != orbital:
            require(options.pop('ozaki2_fixed_moduli') == orbital, 'Wrong archived CASSCF moduli')
        if nested and orbital != response:
            require(options.pop('response_moduli') == response, 'Wrong archived response moduli')
        if not options:
            cas['casscf_opt'].pop('gpu', None)
        if plan['method'] == 'xms-caspt2':
            smith = (cas if nested else final)['smith_opt']
            require(smith.pop('ozaki') == 'auto' and smith.pop('ozaki_moduli') == response,
                    'Wrong archived CASPT2 moduli')
        if plan['method'] == 'sc-nevpt2':
            require(final['nevpt2_opt'].pop('ozaki_moduli') == response, 'Wrong archived NEVPT2 moduli')
    if plan['method'] == 'sc-nevpt2':
        require(final['nevpt2_opt'].pop('ozaki') == ('off' if old == 'fp64' else 'auto'),
                'Wrong archived NEVPT2 precision')
    return spec


def audit_input(spec, plan, row, metadata):
    # Re-auditing a copied run should not require mounting the original
    # compute node's table directory. Its header was checked at preparation.
    require('precision_schema' not in plan or plan['precision_schema'] == PRECISION_SCHEMA, 'Unknown precision schema')
    mode = plan['precision']
    if 'precision_schema' not in plan:
        spec = archived_input(spec, plan)
        mode = 'fp64' if mode == 'fp64' else 'fast'
    expected = job(row['case'], plan['method'], plan['tasks'], row['backend'],
                   precision=mode, reuse_df=plan['reuse_df'])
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


def precision_errors(scope, precision, method):
    """Audit the actual products separately from requests and native fallbacks."""
    iteration = {'fast': 14, 'accurate': 18, 'fp64': 0}[precision]
    setup = 20 if iteration else 0
    options = scope.get('CUDA_CAS_OPTIONS', [])
    if ([r.get('precision') for r in scope.get('GPU_REQUEST', [])] != [precision] or
            [r.get('precision') for r in options] != ([] if method == 'rhf' else [precision])):
        yield 'Missing or inconsistent GPU precision request'
    expected_preconditioner = 'adaptive' if precision == 'fast' else 'fp64'
    if (any(r.get('preconditioner') != expected_preconditioner for r in options) or
            (iteration != 14 and any(r.get('dav_trials') or r.get('schur_trials')
                                     for r in scope.get('CUDA_CI_PRECISION', [])))):
        yield 'Unexpected CASSCF preconditioner'
    rhf = scope.get('rhf_ozaki_moduli', [])
    if any(s not in ('0/20/20', '20/20/20') or not iteration for s in rhf):
        yield 'Inconsistent RHF setup moduli'
    # A resident solver always records its transitions, even for native FP64.
    phases = scope.get('CUDA_SCF_PHASE', [])
    final = scope.get('CUDA_SCF_PRECISION', [])
    if phases or final or scope.get('CUDA_RESIDENT_SCF'):
        if iteration and not rhf:
            yield 'Missing RHF setup moduli'
        expected = [14, 18] if iteration == 14 else [iteration]
        if ([r.get('iteration_moduli') for r in phases] != expected or
                any(r.get('orbital_moduli') not in (0, r.get('iteration_moduli')) for r in phases)):
            yield 'Missing or inconsistent RHF iteration moduli'
        if (len(final) != 1 or final[0].get('final_moduli') != expected[-1] or
                final[0].get('orbital_moduli') not in (0, expected[-1]) or
                final[0].get('final_evaluations', 0) <= 0 or
                final[0].get('fast_evaluations', -1) < 0 or
                (final[0]['fast_evaluations'] > 0) != (iteration == 14)):
            yield 'Missing or inconsistent RHF final evaluation'
    elif rhf or (iteration and not any(r.get('stage') == 'rhf' and r.get('backend') == 'native'
                                       for r in scope.get('GPU_FALLBACK', []))):
        yield 'Missing RHF phase records'
    for tag, keys in (('CUDA_RESIDENT_SCF', ('orbital_moduli',)), ('CUDA_METRIC', ('moduli',)),
                      ('CUDA_SPECTRAL', ('correction_moduli', 'whitening_moduli')),
                      ('CASPT2_GPU_K2EXT_PLAN', ('moduli',)), ('NEVPT2_GEMM', ('moduli',)),
                      ('CAS_RESPONSE_Z_PAIRS', ('moduli', 'requested'))):
        for row in scope.get(tag, []):
            if (any(row.get(k, 0) not in (0, setup) for k in keys) or
                    ((row.get('int8_calls') or row.get('ozaki') or row.get('backend') == 'ozaki') and
                     (not setup or row.get('moduli') != setup))):
                yield f'Inconsistent {tag} moduli'

    for tag in ('CAS_RESPONSE_Y', 'CAS_RESPONSE_CI', 'CASPT2_GPU_COST'):
        for row in scope.get(tag, []):
            # Before the shared-input projection, CI used setup precision.
            # Keep prior plans auditable with their original policy.
            fast_product = precision == 'fast' and (tag == 'CASPT2_GPU_COST' or
                                                    (tag == 'CAS_RESPONSE_CI' and 'shared' in row))
            request = row.get('requested')
            # An explicit memory cap or a native CUDA build disables graph trials.
            if tag == 'CASPT2_GPU_COST' and request == 0 and not (row.get('int8_calls') or row.get('probes')):
                continue
            if (request != (14 if fast_product else setup) or
                    (not setup and (row.get('int8_calls') or row.get('probes')))):
                yield f'Inconsistent {tag} moduli'
    if precision != 'fast' and any(r.get('fp32_seed') for r in scope.get('CUDA_CI_TR', [])):
        yield 'Unexpected FP32 trust-region seed'

    cas = scope.get('cas_precision')
    phases = scope.get('CUDA_CAS_PHASE', [])
    usage = scope.get('CUDA_CAS_USAGE', [])
    if cas == 'FP64' or not cas:
        if (phases or usage or (not cas and scope.get('casscf') == 'cuda') or
                any(scope.get(k) for k in ('CUDA_CAS_ORBITAL', 'CUDA_CAS_PROJECT', 'CUDA_CAS_REDUCE'))):
            yield 'Missing or inconsistent native CASSCF dispatch'
    else:
        if (not iteration or cas != 'OzakiII-20' or scope.get('cas_trial_moduli') != 20 or
                len(phases) != 1 or phases[0].get('setup_moduli') != 20 or
                phases[0].get('iteration_moduli') != iteration or phases[0].get('trial_moduli') != iteration):
            yield 'Missing or inconsistent CASSCF iteration moduli'
        counts = {'setup': 20, 'iteration': iteration}
        if iteration == 14:
            counts['correction'] = 18
        if (any(r.get('source') == 'casscf' for r in scope.get('CASPT2_GPU_FOCK', [])) or
                any(r.get('store') == 'device' for r in scope.get('NEVPT2_HANDOFF', [])) or
                any(r.get('phase') == 'pt2' for r in usage)):
            counts['pt2'] = 20
        if [r.get('phase') for r in usage] != list(counts):
            yield 'Missing or inconsistent CASSCF phase sequence'
        for row in usage:
            if (row.get('mods') != counts.get(row.get('phase')) or
                    any(not isinstance(row.get(k), int) or row[k] < 0 for k in ('ozaki_half', 'ozaki_dense'))):
                yield 'Inconsistent CASSCF phase usage'
        for tag in ('CUDA_CAS_HALF', 'CUDA_CAS_GEMM', 'CUDA_CAS_ORBITAL'):
            for row in scope.get(tag, []):
                count = counts.get(row.get('phase'))
                if (not count or (tag == 'CUDA_CAS_GEMM' and row.get('selected') not in ('fp64', f'ozaki{count}'))
                        or (tag != 'CUDA_CAS_GEMM' and row.get('mods') != count)):
                    yield f'Missing or inconsistent {tag} phase or moduli'
        for tag in ('CUDA_CAS_PROJECT', 'CUDA_CAS_REDUCE', 'CUDA_CAS_REDUCE_PROBE',
                    'CUDA_CAS_STREAM_REDUCE', 'CUDA_CAS_REUSE'):
            if any(r.get('mods') not in (iteration, 18) for r in scope.get(tag, [])):
                yield f'Inconsistent {tag} moduli'

    requests = scope.get('CASPT2_GPU_REQUEST', [])
    if (method == 'xms-caspt2' and not requests) or any(
            r.get('moduli') != setup or r.get('iteration_moduli', 0) != iteration for r in requests):
        yield 'Missing or inconsistent CASPT2 request'
    products = scope.get('CASPT2_GPU_ITERATION', [])
    residuals = scope.get('CASPT2_GPU_RESIDUAL', [])
    if [r.get('state') for r in products] != ([r.get('state') for r in residuals] if iteration else []):
        yield 'Missing or inconsistent CASPT2 iterative product records'
    for residual, row in zip(residuals, products):
        correction = row.get('correction_moduli')
        if (row.get('requested') != iteration or any(not isinstance(row.get(key), int) or row[key] < 0
                for key in ('int8_calls', 'fp64_calls', 'fp32_steps', 'correction_int8', 'correction_fp64'))
                or row.get('moduli') != (iteration if row['int8_calls'] else 0)
                or correction not in (0, 18)
                or (iteration != 14 and (row['fp32_steps'] or correction))
                or (iteration == 14 and residual.get('reason') == 'none' and not correction)
                or (not correction and (row['correction_int8'] or row['correction_fp64']))):
            yield 'Inconsistent CASPT2 iterative product'


def dispatch_errors(scope, reuse_df, fp64):
    probes = scope.get('CUDA_CAS_ORBITAL', [])
    hits = scope.get('CUDA_CAS_ORBITAL_HITS', [])
    selected = {r.get('mods', 18) for r in probes if r.get('selected') == 'direct'}
    if any(r.get('selected') == 'direct' and r.get('mismatch') != 0 for r in probes):
        yield 'CASSCF direct orbital probe did not match the library'
    for row in hits:
        if 'mods14' not in row and 'mods18' not in row:
            continue  # Older logs only report the total.
        counts = {m: row.get(f'mods{m}') for m in (14, 18)}
        if (any(not isinstance(v, int) or v < 0 or (v and m not in selected) for m, v in counts.items())
                or sum(counts.values()) != row['total']):
            yield 'Inconsistent CASSCF direct orbital hits'
    projects = scope.get('CUDA_CAS_PROJECT', [])
    for row in projects:
        choice = row.get('selected')
        if ((choice == 'direct' and row.get('mismatch') != 0) or
                (choice == 'imma' and row.get('mma_mismatch') != 0) or
                choice not in ('library', 'direct', 'imma')):
            yield 'CASSCF projection probe did not match the library'
    for row in scope.get('CUDA_CAS_PROJECT_HITS', []):
        if (not isinstance(row['total'], int) or row['total'] < 0 or
                (row['total'] and not any(r.get('selected') in ('direct', 'imma') for r in projects))):
            yield 'Inconsistent CASSCF projection hits'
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
               'CASPT2_GPU_REQUEST': ('ozaki', 'iteration_moduli'),
               'CASPT2_GPU_ITERATION': ('moduli', 'int8_calls'), 'NEVPT2_GEMM': ('ozaki',),
               'CAS_RESPONSE_Y': ('requested', 'int8_calls', 'probes'),
               'CASPT2_GPU_COST': ('requested', 'int8_calls', 'probes'),
               'CAS_RESPONSE_CI': ('requested', 'int8_calls', 'probes'), 'CUDA_CI_TR': ('fp32_seed',),
               'CAS_RESPONSE_Z_PAIRS': ('moduli', 'int8_calls')}
    if (probes or hits or scope.get('rhf_ozaki_moduli') or scope.get('cas_precision', 'FP64') != 'FP64' or
            any(r.get('iteration_moduli') or r.get('orbital_moduli') for r in scope.get('CUDA_SCF_PHASE', [])) or
            scope.get('CUDA_CAS_PHASE') or scope.get('CUDA_CAS_USAGE') or scope.get('CUDA_CAS_PROJECT') or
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
            if 'precision_schema' in plan and row['driver'] != 'guga':
                result['solver_errors'].extend(precision_errors(
                    result['coverage'], plan['precision'], plan['method']))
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
    require(plan.get('precision_schema', PRECISION_SCHEMA) == PRECISION_SCHEMA, 'Unknown precision schema')
    samples = [sample(root, plan, row) for row in plan['jobs']]
    require(samples, 'Empty run plan')
    groups, differences = summarize(samples)
    summary = dict(plan=plan, cases=groups, samples=samples)
    if 'precision_schema' not in plan:
        return summary  # Preserve the original files when inspecting archived jobs.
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


def gpu_differences(reference, current):
    """Pair each GPU sample with the first matching audited accurate sample."""
    plan = reference['plan']
    require(plan['precision'] == 'accurate', 'GPU reference must use --precision accurate')
    require(plan.get('precision_schema') == current['plan'].get('precision_schema') == PRECISION_SCHEMA,
            'Cannot compare different precision schemas')
    require(plan['method'] == current['plan']['method'] and
            set(plan['tasks']) == set(current['plan']['tasks']), 'Different methods or tasks')

    def usable(row):
        return (row['backend'] == 'gpu' and row['execution'] == 'completed' and
                row['convergence'] == 'converged' and not row['solver_errors'])

    refs = {}
    for row in reference['samples']:
        if usable(row) and row['operator_accuracy'] != 'investigate':
            refs.setdefault(row['case'], row)
    differences = []
    for row in current['samples']:
        if not usable(row):
            continue
        name = row['case']
        require(name in refs, f'No usable accurate GPU reference for {name}')
        ref = refs[name]
        for item in compare(ref, row):
            differences.append(dict(case=name, reference=ref['path'], sample=row['path'], **item))
    require(differences, 'No comparable GPU samples')
    return differences


def report(path, display, gpu_reference=None):
    roots = [path] if (path/'plan.json').is_file() else sorted(p.parent for p in path.glob('*/plan.json'))
    require(roots, f'No run plans under {path}')
    failed = False
    if gpu_reference is not None:
        require((path/'plan.json').is_file(), 'Use one run directory with --gpu-reference')
        reference = audit(gpu_reference)
    for root in roots:
        summary = audit(root)
        if 'precision_schema' in summary['plan']:
            print(root/'summary.json')
        else:
            print(root, 'archived', summary['plan']['precision'], 'read-only')
        for row in summary['samples']:
            print(row['path'], row['execution'], row['convergence'], row['accuracy'], row['timing'],
                  'operators=' + row['operator_accuracy'],
                  *row['solver_errors'], row.get('execution_error', ''))
            failed |= (bool(row['solver_errors']) or row['execution'] != 'completed' or
                       'investigate' in (row['accuracy'], row['operator_accuracy']))
        if gpu_reference is not None:
            differences = gpu_differences(reference, summary)
            columns = ['case', 'reference', 'sample', 'stage', 'item', 'error', 'target', 'ratio', 'accuracy', 'phase']
            for d in differences:
                d['reference'] = str(gpu_reference/d['reference'])
            csv_file(root/'gpu-differences.csv', columns, differences)
            for case in summary['cases']:
                rows = [d for d in differences if d['case'] == case]
                if rows:
                    print(case, 'GPU accurate', 'over_target=' + str(sum(d['accuracy'] == 'over_target' for d in rows)),
                          'investigate=' + str(sum(d['accuracy'] == 'investigate' for d in rows)),
                          f"max_ratio={max(d['ratio'] for d in rows):.5g}")
            failed |= any(d['accuracy'] == 'investigate' for d in differences)
        if display:
            for name, group in summary['cases'].items():
                print(name, *(f"{k} n={v['n']} median={v['median_wall_s']:.6f}s" for k, v in group.items()
                              if isinstance(v, dict)),
                      f"speedup={group['speedup']:.3f}" if 'speedup' in group else '')
    return int(failed)
