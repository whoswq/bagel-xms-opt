"""Re-read immutable job records. Public results are never edited here."""
from collections import defaultdict
import csv
import json
import math
import re
from statistics import median

from .accuracy import compare, LEVELS
from .archive import archived_input
from .cases import CASES, HF_METHODS, SUITE, base
from .methods import casscf
from .methods.open_hf import gpu_evidence
from .precision import dispatch_errors, precision_errors
from .prepare import ADAPTERS, PRECISION_SCHEMA, job
from .timings import observe, require, timing_gaps

DIFFERENCE_COLUMNS = ['case', 'reference', 'sample', 'stage', 'item', 'error', 'target', 'ratio', 'accuracy', 'phase']


def read(path):
    def finite(x):
        value = float(x)
        require(math.isfinite(value), f'Nonfinite value in {path}')
        return value
    return json.loads(path.read_text(), parse_float=finite, parse_constant=finite)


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
    if row['driver'] == 'guga':
        require(plan['method'] == 'casscf' and plan['tasks'] == ['energy'], 'Unexpected legacy GUGA task')
        require(CASES[row['case']].get('legacy', {}).get('guga'), 'Unexpected historical GUGA input')
        expected = base(row['case'])
        expected['bagel'][0]['gpu'].update(csf=False, reuse_cas_df=False)
    elif plan['method'] not in HF_METHODS and 'table' not in metadata:
        require(CASES[row['case']].get('auto_table'), 'Missing CSF table metadata')
    elif plan['method'] not in HF_METHODS:
        for block in expected['bagel']:
            if block['title'] == 'forces':
                block = block['method'][0]
            if 'csf_table' in block:
                block['csf_table'] = metadata['table']['path']
    require(expected == spec, 'Input differs from the standard model or declared dispatch')


def check_exports(folder, row):
    """Check the public ten-decimal exports against the parsed full precision log."""
    vectors = row['vectors']
    expected = {}
    if vectors:
        energies = row['energies']
        expected['ENERGY.out'] = [[f'{value:.10f}'] for value in energies.get('xms', energies['casscf'])]
        for name, values in vectors.items():
            job = SUITE['derivatives'][name]
            suffix = str(job['target'])
            if name == 'nac':
                suffix += '_' + str(job['target2'])
            file = f"{job['title'].upper()}_{suffix}.out"
            rows = [['0', '1', '2']]
            for index in range(0, len(values), 3):
                rows.append([str(index // 3), *(f'{x:.10f}' for x in values[index:index+3])])
            expected[file] = rows
    files = {p.name for pattern in ('ENERGY.out', 'FORCE*.out', 'NACME*.out') for p in folder.glob(pattern)}
    require(files == expected.keys(), f'Missing or unexpected exports: {sorted(files ^ expected.keys())}')
    for file, rows in expected.items():
        actual = [line.split() for line in (folder/file).read_text().splitlines() if line.strip()]
        require(actual == rows, f'{file} differs from logged state or Cartesian data')


def parse(text, result, spec, method, folder=None):
    blocks = spec['bagel']
    require(not re.search(r'\b(?:nan|inf(?:inity)?)\b', text, re.I), 'Nonfinite output')
    require(not any(k in text for k in ('EXCEPTION', 'ERROR:', 'Convergence not reached', 'Max iteration reached')),
            'BAGEL exception or solver failure')
    hf_energy = casscf.scf(text, result, blocks[1])
    if method in HF_METHODS:
        return
    if folder:
        guess = blocks[2]
        base = folder/'driver' if result['driver'] == 'guga' else folder
        result['active_guess'] = casscf.read_guess(base/guess['diagnostics'], result['case'], guess, hf_energy)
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


def _backends(result):
    """Summarize execution evidence. An enabled option or proposed GPU route is not a hit."""
    scope, work, resources = result['coverage'], result['work'], result['resources']
    hf = 'rohf' if 'rohf' in scope else 'rhf'
    stages = {hf: scope[hf]}
    if 'casscf' not in scope:
        return stages
    if result['driver'] == 'guga':
        return dict(stages, casscf=scope['casscf'], ci=scope['ci'])
    unknown = 'unreported' if result['backend'] == 'gpu' else 'cpu'
    cas_cpu = any(r.get('stage') == 'casscf' and r.get('backend') == 'cpu'
                  for r in scope.get('GPU_FALLBACK', []))
    ci_cpu = any(r.get('selected') == 'host' for r in scope.get('CUDA_CI_ROUTE', []))
    stages['casscf'] = 'cpu' if cas_cpu else 'cuda' if scope.get('cas_precision') else unknown
    stages['ci'] = 'cpu' if cas_cpu or ci_cpu else unknown
    if any(r.get('solves', 0) > 0 for r in resources.get('CUDA_CI', [])):
        stages['ci'] = 'cuda'

    def solver_backend(active, gpu, host, missing):
        if not active:
            return 'skipped'
        if missing:
            return unknown
        return 'cuda' if gpu == active else 'cpu' if host == active else 'mixed'

    if 'amplitudes' in work:
        for name in ('fock', 'k2ext', 'rdm'):
            tag = 'CASPT2_GPU_' + name.upper()
            observed = scope[name] if tag in resources or tag in scope else [unknown]
            stages[name] = 'mixed' if len(observed) > 1 else observed[0]
        stages['amplitudes'] = solver_backend(len(work['amplitudes']), len(scope['gpu_amplitude_states']),
                                              len(scope['host_amplitude_states']), scope['unreported_amplitude_states'])
        if 'lambda_rhs' in work:
            active = work['lambda_rhs'] - scope['skipped_lambda_rhs']
            stages['lambda'] = solver_backend(active, scope['gpu_lambda_rhs'], scope['host_lambda_rhs'],
                                              scope.get('unreported_lambda_rhs'))
    if 'z' in work:
        # Both derivative targets share the session. CUDA indicates activity
        # in this session, not execution of every response operator on device.
        session = [r.get('backend') for r in scope.get('CAS_RESPONSE', [])]
        records = scope.get('CAS_RESPONSE_STAGE', [])
        calls = any(r.get('calls', 0) > r.get('failed', 0) for r in records)
        failed = any(r.get('failed') for r in records)
        if session == ['cuda'] and calls:
            stages['response'] = 'mixed' if failed else 'cuda'
        else:
            stages['response'] = 'cpu' if session == ['cpu'] or failed else unknown
    return stages


def _backend_errors(result, plan):
    scope = result['coverage']
    stages = scope['stages']
    current = 'precision_schema' in plan and result['driver'] != 'guga'
    hf = 'rohf' if 'rohf' in stages else 'rhf'
    if result['driver'] != 'guga' and stages[hf] != ('cuda' if result['backend'] == 'gpu' else 'cpu'):
        yield f'Unexpected {hf.upper()} backend'
    if result['backend'] == 'cpu':
        if current and any(v in ('cuda', 'mixed') for k, v in stages.items() if k != hf):
            yield 'Unexpected CUDA activity in CPU job'
        if hf == 'rohf' and (result['work']['scf']['jk_calls'] or result['resources'].get('CUDA_JK')
                            or scope.get('CUDA_OPEN_HF')):
            yield 'Unexpected CUDA activity in CPU ROHF'
        return
    yield from dispatch_errors(scope, plan['reuse_df'], not current and plan['precision'] == 'fp64')
    if not current:
        return
    yield from precision_errors(scope, plan['precision'], plan['method'])
    if hf == 'rohf':
        try:
            gpu_evidence(result, result['work']['scf'], hf, plan['precision'])
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            yield f'Invalid ROHF GPU evidence: {exc}'
    if 'correlated_closed' in result['work']:
        # The standard XMS model freezes all core pairs. A successful
        # resident solve with no other closed pairs has only ARBS and ARST.
        pair_only = result['work']['correlated_closed'] == 0
        if any(r.get('reason') == 'none' and (r.get('sectors') == 2) != pair_only
               for r in scope.get('CASPT2_GPU_RESIDUAL', [])):
            yield 'Unexpected CASPT2 residual sectors'
    for field in ('amplitudes', 'lambda_states'):
        for row in result['work'].get(field, []):
            if 'gpu_steps' in row and (not isinstance(row['gpu_steps'], int) or not 0 <= row['gpu_steps'] <= row['iters']):
                yield f'Invalid GPU steps in {field}'
    if stages.get('response') == 'unreported' and scope.get('CAS_RESPONSE'):
        yield 'Inconsistent response backend and stage calls'


def sample(root, plan, row):
    name, mode = row['case'], row['backend']
    folder = root/mode/f"{name}-{row['sample']}"
    result = dict(row, path=str(folder.relative_to(root)), execution='incomplete', convergence='unknown',
                  coverage={}, timing='missing', accuracy='unpaired', accepted=False, solver_errors=[])
    try:
        status = read(folder/'exit.json')
        # Only copy process measurements. A saved status cannot declare the
        # backend, numerical agreement, or acceptance of the run.
        fields = ('code', 'error', 'wall_s', 'peak_rss_kib', 'log_bytes', 'gpu_process_samples',
                  'gpu_process_peak_mib', 'unchanged')
        result.update((k, status[k]) for k in fields if k in status)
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
        result['coverage']['stages'] = _backends(result)
        result['solver_errors'].extend(_backend_errors(result, plan))
        if 'precision_schema' in plan and result['vectors']:
            result['exports'] = 'failed'
            check_exports(folder, result)
            result['exports'] = 'complete'
        if not status.get('unchanged'):
            result['solver_errors'].append('Executable or CSF table changed')
        if result['execution'] == 'completed' and status.get('unchanged'):
            result['missing_timers'], result['missing_details'] = timing_gaps(result, plan['method'], spec['bagel'])
            settings = metadata['settings']
            threads = str(plan['threads'])
            result['settings_match'] = (settings['OMP_NUM_THREADS'] == settings['MKL_NUM_THREADS'] == threads
                                        and bool(settings['CUDA_VISIBLE_DEVICES']) == (mode == 'gpu'))
            if 'device' in plan and mode == 'gpu':
                result['settings_match'] &= settings['CUDA_VISIBLE_DEVICES'] == plan['device']
            if not result['settings_match'] or (row['driver'] != 'guga' and result['threads'] != [plan['threads']]):
                result['solver_errors'].append('Unexpected host threads or device selection')
            if row['driver'] == 'guga':
                result['timing'] = 'single_driver'
            elif not result['solver_errors'] and 'wall_s' in status:
                result['timing'] = 'partial' if result['missing_timers'] else 'comparable'
    except (ArithmeticError, OSError, ValueError, TypeError, KeyError, IndexError, StopIteration) as exc:
        result['solver_errors'].append(str(exc) or type(exc).__name__)
    return result


def _usable(row):
    return row['execution'] == 'completed' and row['convergence'] == 'converged' and not row['solver_errors']


def summarize(samples):
    by_case = defaultdict(list)
    for row in samples:
        by_case[row['case']].append(row)
    differences = []
    groups = {}
    for case, rows in by_case.items():
        good = [r for r in rows if _usable(r)]
        group = {}
        if good:
            reference = next((r for r in good if r['backend'] == 'cpu'), good[0])
            reference['accuracy'] = 'unpaired'
            for row in good:
                if row['path'] == reference['path']:
                    continue
                try:
                    diffs = list(compare(reference, row))
                    require(diffs, 'No comparable observables')
                except (ArithmeticError, ValueError) as exc:
                    row['accuracy'] = 'unavailable'
                    row['solver_errors'].append(str(exc))
                    continue
                reference['accuracy'] = 'reference'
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
    csv_file(root/'differences.csv', DIFFERENCE_COLUMNS, differences)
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

    refs = {}
    for row in reference['samples']:
        if row['backend'] == 'gpu' and _usable(row) and row['operator_accuracy'] != 'investigate':
            refs.setdefault(row['case'], row)
    differences = []
    for row in current['samples']:
        if row['backend'] != 'gpu' or not _usable(row):
            continue
        name = row['case']
        require(name in refs, f'No usable accurate GPU reference for {name}')
        ref = refs[name]
        require(ref is not row, 'Cannot use a sample as its own GPU reference')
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
        require(path.resolve() != gpu_reference.resolve(), 'Use a separate run directory for --gpu-reference')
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
            for d in differences:
                d['reference'] = str(gpu_reference/d['reference'])
            csv_file(root/'gpu-differences.csv', DIFFERENCE_COLUMNS, differences)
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
