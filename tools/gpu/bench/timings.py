"""Read actual BAGEL dispatch, counters and timers. Never infer nested wall times by addition."""
from collections import defaultdict
import math
import re

from .accuracy import measure
from .cases import HF_METHODS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    try:
        return int(value)
    except ValueError:
        try:
            x = float(value)
        except ValueError:
            return value
        require(math.isfinite(x), 'Nonfinite value')
        return x


def _record(tag, line):
    row = {}
    if tag in ('CUDA_CAS_ORBITAL_HITS', 'CUDA_CAS_PROJECT_HITS'):
        row['total'] = number(line.split()[0])
    for key, value in re.findall(r'(\w+)=([^\s]+)', line):
        require(key not in row, f'Duplicate {key} in {tag}')
        row[key] = number(value)
    return row


def records(text, tag):
    return [_record(tag, line) for line in re.findall(r'^[ \t]*' + re.escape(tag) + r'[ \t]+([^\n]+)', text, re.M)]


def ordered(text, tag, n):
    rows = sorted(records(text, tag), key=lambda r: r['state'])
    require([r['state'] for r in rows] == list(range(n)), f'Incomplete or duplicate {tag}')
    return rows


_TIMING_TAGS = (
    'AVAS_TIMING', 'CUDA_METRIC', 'CUDA_JK', 'CUDA_AO_ORTHOG', 'CUDA_DF_EXPORT',
    'CASPT2_GPU_K2EXT', 'CASPT2_GPU_FOCK'
)

_COVERAGE_TAGS = (
    'GPU_REQUEST', 'GPU_FALLBACK', 'CUDA_METRIC', 'CUDA_SPECTRAL', 'CUDA_CHOLESKY', 'CUDA_CHOLESKY_FALLBACK',
    'CUDA_RESIDENT_SCF', 'CUDA_SCF_PRECISION', 'CUDA_SCF_PHASE', 'CUDA_SCF_ROUTE', 'CUDA_OPEN_HF', 'CUDA_OPEN_REFERENCE',
    'CUDA_CAS_PHASE', 'CUDA_CAS_USAGE', 'CUDA_CAS_HANDOFF',
    'CUDA_CAS_PAIRS', 'CUDA_CAS_HESSIAN', 'CUDA_CAS_HESSIAN_FINISH', 'CUDA_CI_TR',
    'CUDA_CAS_ORBITAL', 'CUDA_CAS_ORBITAL_HITS', 'CUDA_CAS_PROJECT', 'CUDA_CAS_PROJECT_HITS',
    'CUDA_CAS_REDUCE', 'CUDA_CAS_REDUCE_PROBE', 'CUDA_CAS_STREAM_REDUCE', 'CUDA_CAS_REUSE',
    'CUDA_CAS_LEASE', 'CUDA_CAS_OPTIONS', 'CUDA_CAS_ADAPTIVE', 'CUDA_CAS_TRIAL',
    'CUDA_CAS_DEVICE', 'CUDA_CAS_HALF', 'CUDA_CAS_GEMM', 'CUDA_CI_PRECISION', 'CUDA_CI_ROUTE', 'CUDA_CI_PLAN',
    'CUDA_CI_CAPACITY', 'CUDA_CI_TILED', 'CUDA_CI_TILED_PRODUCT',
    'CASPT2_TABLE_FREE_RDM', 'CASPT2_ENERGY_CAPACITY', 'CASPT2_RESIZE',
    'WIDE_SIGMA', 'GUGA_GRAPH',
    'CSF_MAP', 'DAV_RECYCLE', 'CASPT2_GPU_REQUEST', 'CASPT2_GPU_FALLBACK', 'CASPT2_GPU_OZAKI',
    'CASPT2_GPU_ITERATION', 'CASPT2_GPU_RESIDUAL', 'CASPT2_GPU_DECI', 'CASPT2_GPU_DENSITY', 'CASPT2_V2_DIAG',
    'CASPT2_GPU_DECI_CHECK', 'CASPT2_GPU_DECI_OFFLOAD', 'CASPT2_GPU_GRAPH', 'CASPT2_GPU_CI_PLAN',
    'CASPT2_GPU_DENOM', 'CASPT2_GPU_LAMBDA_SOURCE', 'CAS_RESPONSE_CI_ROWS',
    'CASPT2_GPU_BUDGET', 'CAS_RESPONSE_PHASE', 'CASPT2_RDM_ROOTS', 'CASPT2_RDM_WINDOW',
    'CASPT2_GPU_COST', 'CASPT2_GRAD_DF', 'CASPT2_GRAD_DF_CHECK', 'CASPT2_GPU_SCHUR', 'CAS_RESPONSE_BATCH',
    'CASPT2_GPU_RESIDENT_AUDIT', 'CAS_RESPONSE_Z_WORKSPACE', 'CASPT2_GPU_SERIAL',
    'CAS_RESPONSE_DF3', 'CAS_RESPONSE_Y', 'CAS_RESPONSE_CI', 'CAS_RESPONSE_CI_ACTION',
    'CUDA_SCF_WHITEN', 'CASPT2_GPU_K2EXT', 'CASPT2_GPU_K2EXT_PLAN', 'CASPT2_GPU_FOCK', 'NEVPT2_HANDOFF',
    'NEVPT2_GEMM', 'CAS_RESPONSE', 'CAS_RESPONSE_STAGE', 'CAS_RESPONSE_Z_PAIRS',
    'CAS_RESPONSE_Z_GRAM', 'CAS_RESPONSE_Z_FULLZ', 'CAS_RESPONSE_Z_STREAMED', 'AVAS_TIMING'
)

_RESOURCE_TAGS = (
    'BAGEL_RMA_SCRATCH', 'BAGEL_RMA_SCRATCH_BACKEND', 'CUDA_JK', 'CUDA_SCF_TRANSFERS',
    'CUDA_CAS_TRAFFIC', 'CUDA_CI', 'CASPT2_GPU_RDM', 'CASPT2_GPU_K2EXT_PLAN',
    'CASPT2_GPU_RESIDUAL', 'CASPT2_GPU_SUBSPACE', 'NEVPT2_CUDA_GRAM', 'CAS_RESPONSE',
    'CAS_RESPONSE_Z_WORKSPACE', 'CAS_RESPONSE_CI_ROWS', 'CASPT2_GPU_BUDGET', 'CAS_RESPONSE_PHASE',
    'CASPT2_RDM_ROOTS', 'CASPT2_RDM_WINDOW'
)

_THRESHOLD_TAGS = ('RHF_THRESH', 'ROHF_THRESH', 'CAS_THRESH', 'CASPT2_RESIDUAL_TARGET', 'CAS_RESPONSE_Z')


def _collect(text, tags):
    # Several counters also supply stage timers and device resource use.
    # Scan the log once and give all three views the same records.
    logged = defaultdict(list)
    for tag, line in re.findall(r'^[ \t]*([A-Z][A-Z0-9_]*)[ \t]+([^\n]+)', text, re.M):
        if tag in tags:
            logged[tag].append(_record(tag, line))
    return logged


def timings(text, tasks, logged=None):
    if logged is None:
        logged = _collect(text, {'CUDA_CAS_PROFILE', *_TIMING_TAGS})
    stages = defaultdict(list)
    limits = {}
    for key, value in re.findall(r'^[ \t]*[-*o][ \t]+([A-Za-z][^=\n]+?)[ \t]{2,}(\d+\.\d+)[ \t]*$', text, re.M):
        stages[key].append(float(value))
        if float(value) == 0:
            limits[key] = .5 * 10**-len(value.partition('.')[2])
    work = {}
    for line in re.findall(r'\[CASOPT_PROF\] (.*)', text):
        first, _, sigmas = line.partition('sigmas(')
        for key, val, unit in re.findall(r'(\w+)=([\d.]+)(s?)', first):
            if unit or '.' in val:
                # Before hvp was introduced, K included the complete resident Hessian action.
                if key == 'K' and 'hvp=' not in first:
                    key = 'legacy_micro_K'
                stages['CASSCF.' + key].append(float(val))
                if float(val) == 0 and '.' in val:
                    limits['CASSCF.' + key] = .5 * 10**-len(val.partition('.')[2])
            else:
                work[key] = int(val)
        work['sigmas'] = {key: int(value) for key, value in re.findall(r'(\w+)=(\d+)', sigmas)}
    for key in ('micro', 'macro'):
        total = stages.get('CASSCF.' + ('micro' if key == 'micro' else 'macro_sum'))
        count = work.get(key + 's')
        if count and total:
            stages[f'CASSCF.{key}_mean'] = [sum(total)/count]
    # State-parallel profiling records are cumulative, with a separate group for each solve.
    profiles = re.findall(r'^[ \t]*((?:CASPT2|RO?HF|AVAS)_\w+_PROFILE|CASPT2_ITER_DETAIL|'
                          r'ZCASSCF_PROFILE) (.+)$', text, re.M)
    # These are children of apply. Only accept continuation lines attached to a Z report.
    part = re.compile(r'\n[ \t]+(trial|amat|orb|fin)[ \t]*:[ \t]*([^\n]+)')
    for header in re.finditer(r'^[ \t]*ZCASSCF_PROFILE [^\n]+', text, re.M):
        pos = header.end()
        while line := part.match(text, pos):
            profiles.append(('ZCASSCF_PROFILE.' + line[1], line[2]))
            pos = line.end()
    for tag, line in profiles:
        phase = re.search(r'\btag=(\w+)', line)
        label = tag + ('.' + phase[1] if phase else '')
        for key, val in re.findall(r'(\w+)=([\d.eE+\-]+)s?(?=[)\s]|$)', line):
            if key in ('iters', 'calls', 'states', 'steps', 'recycle_zero', 'recycle_seeded', 'skip_sall_copy'):
                work.setdefault(label + '.' + key, []).append(int(val))
            else:
                stages[label + '.' + key].append(float(val))
                if float(val) == 0 and '.' in val:
                    limits[label + '.' + key] = .5 * 10**-len(val.partition('.')[2])
    for tag in _TIMING_TAGS:
        for row in logged.get(tag, []):
            for k, v in row.items():
                if k.endswith('_s') or k in ('seconds', 'projection', 'select', 'rotation_checks'):
                    stages[tag + '.' + k].append(v)
    for row in logged.get('CUDA_CAS_PROFILE', []):
        work['cas_device_samples'] = row['samples']
        for key, value in row.items():
            if key.endswith('_ms'):
                stages['CUDA_CAS_PROFILE.' + key[:-3]].append(value / 1000)
    for key in ('CASPT2_ITER_PROFILE.total', 'CASPT2_ITER_PROFILE.exec_q', 'CASPT2_ITER_PROFILE.solver'):
        if key in stages:
            stages[key + '_state_sum'] = stages.pop(key)
            if key in limits:
                limits[key + '_state_sum'] = limits.pop(key)
    batch = re.findall(r'lambda_batch solved .*?op_calls=(\d+).*?\) in ([\d.]+) s', text)
    if batch:
        work['lambda_batch_calls'] = sum(int(k) for k, _ in batch)
        stages['lambda_batch'] = [float(v) for _, v in batch]
    for key, values in stages.items():
        require(all(0 <= v < math.inf for v in values), f'Invalid timer {key}')
    # Targets are submitted in this order by prepare. Never split a common timer.
    targets = [t for t in ('gradient', 'nac') if t in tasks]
    derivative = defaultdict(dict)
    for key, values in stages.items():
        if key.startswith(('dshift unified', 'Z-CASSCF object', 'Z-CASSCF solve (nested)')):
            continue
        if targets and key.startswith(('CASPT2 lambda', 'CI derivative', 'Correlated density', 'dshift',
                'Fused direct4', 'T1 norm', 'Postprocessing SMITH', 'Yrs ', 'Z-CASSCF',
                'Effective densities', 'Gradient integral', 'Gradient computed with', 'lambda_batch')):
            if len(values) == len(targets):
                for target, value in zip(targets, values):
                    derivative[target][key] = value
            elif len(values) == 1:
                derivative['shared'][key] = values[0]
            else:
                derivative['unassigned'][key] = values
    return dict(stages_s=dict(stages), upper_bounds_s=limits, derivative_s=dict(derivative), work=work)


def timing_gaps(result, method, blocks):
    """Distinguish missing top-level timers from optional profiling details."""
    timers = result['stages_s']
    stages = ['METHOD: '+b['title'].upper() for b in blocks]
    if method not in HF_METHODS:
        stages += ['AVAS_TIMING.projection', 'CASSCF.total', 'CASSCF.micro', 'CASSCF.semi']
    if method in ('xms-caspt2', 'mrci'):
        stages += ['MO integral evaluation', 'RDM + denominator evaluation']
        stages += (['CASPT2 energy evaluation'] if method == 'xms-caspt2'
                   else ['MRCI energy evaluation', 'MRCI+Q energy evaluation'])
    if result['work'].get('z_stops'):
        stages += ['Z-CASSCF iterations', 'Z-CASSCF true residual audit', 'Gradient computed with']
    elif blocks[-1]['title'] == 'forces':
        stages += ['Z-CASSCF solution', 'Effective densities', 'Gradient integral contraction']
    hf = 'ROHF' if blocks[1]['title'] == 'rohf' else 'RHF'
    details = [hf + key for key in ('.J', '.K', '.whitening', '.three_center')] + ['DIIS', 'Diag']
    if result['work'].get('z_stops'):
        details += ['Effective densities', 'Gradient integral contraction']
    if method not in HF_METHODS:
        details += ['AVAS_TIMING.select', 'AVAS_TIMING.rotation_checks', 'CASSCF.macro_sum',
                    'CASSCF.fci_solve', 'CASSCF.rdm', 'CASSCF.hvp', 'CASSCF.gradient']
    if method == 'xms-caspt2':
        details += ['CASPT2_MO_PROFILE.fock', 'CASPT2_MO_PROFILE.k2ext',
                    'CASPT2_RDM_PROFILE.diagonalize', 'CASPT2.reference_rotation',
                    'CASPT2.rdm1', 'CASPT2.rdm2', 'CASPT2.rdm3', 'CASPT2.rdm4f']
    if method == 'sc-nevpt2':
        details += ['NEVPT2.gram', *[f'NEVPT2.sector_{i}' for i in range(8)]]
    if method == 'mrci':
        details += ['MRCI.action', 'MRCI.rdm', 'MRCI+Qrot energy evaluation']
    return [k for k in stages if k not in timers], [k for k in details if k not in timers]


def observe(text, tasks):
    logged = _collect(text, {'CUDA_CAS_PROFILE', *_TIMING_TAGS, *_COVERAGE_TAGS, *_RESOURCE_TAGS, *_THRESHOLD_TAGS})
    summary = timings(text, tasks, logged)
    cuda = re.findall(r'^[ \t]*(?:CUDA DF-RHF|CUDA Ozaki|CUDA_\w+|CAS_RESPONSE\w*|CASPT2_GPU_\w+|'
                      r'NEVPT2_(?:HANDOFF|CUDA\w*|GRAM\w*|GEMM)|GPU_\w+) .+$', text, re.M)
    fallback = re.findall(r'^.*(?:\bfallback\b|(?<!abs)_FALLBACK|fell back|using host|Qrot skipped|'
                          r'\breason=(?!none|ok)\w+).*$', text, re.I | re.M)
    coverage = dict(rhf='cuda' if re.search(r'^[ \t]*CUDA DF-RHF device=\d+(?=\s|$)', text, re.M) else 'cpu',
                    diagnostics=list(dict.fromkeys(s.strip() for s in cuda)),
                    fallback=list(dict.fromkeys(s.strip() for s in fallback)))
    coverage.update((tag, logged[tag]) for tag in _COVERAGE_TAGS if tag in logged)
    cas = re.findall(r'^[ \t]*CUDA_CASSCF (FP64|OzakiII-\d+)(?: trial_moduli=(\d+))?(?=\s|$)', text, re.M)
    if cas:
        coverage['cas_precision'] = cas[0][0] if len(cas) == 1 else 'inconsistent'
        coverage['cas_trial_moduli'] = int(cas[0][1]) if cas[0][1] else None
    coverage['rhf_ozaki_moduli'] = re.findall(r'^[ \t]*CUDA Ozaki II GEMMul8 \S+ moduli=(\S+)', text, re.M)
    summary['resources'] = {tag: logged[tag] for tag in _RESOURCE_TAGS if tag in logged}
    summary['operator_checks'] = []
    for line in re.findall(r'^[ \t]*(?:GPU_CHECK |CUDA_CAS_ERI ).+$', text, re.M):
        tag, label, *_ = line.split()
        row, = records(line, tag)
        error = row.get('norm_error', row.get('error'))
        if error is not None and 'target' in row:
            summary['operator_checks'].append(dict(item=label if tag == 'GPU_CHECK' else 'active_eri',
                                                   **measure(error, row['target'])))
    for row in coverage.get('CASPT2_GPU_DECI_CHECK', ()):
        field = 'density' if 'density' in row else 'step'
        check = measure(row['error'], 1.e-12 * max(1., row['scale']))
        # C++ evaluates the flag before rounding the printed norms.
        if row['failed'] and check['accuracy'] == 'within_target':
            check['accuracy'] = 'over_target'
        summary['operator_checks'].append(dict(item=f'deci_{field}_{row[field]}', **check))
    for row in coverage.get('CASPT2_GRAD_DF_CHECK', ()):
        if 'scale' in row:
            check = measure(row['diff'], 1.e-11 * max(1., row['scale']))
            if row['failed'] and check['accuracy'] == 'within_target':
                check['accuracy'] = 'over_target'
            summary['operator_checks'].append(dict(item='grad_df_' + row['matrix'], **check))
    thresholds = {k: logged.get(k, []) for k in _THRESHOLD_TAGS}
    threads = sorted(set(map(int, re.findall(r'using (\d+) threads per process', text))))
    summary.update(coverage=coverage, effective_thresholds=thresholds, threads=threads,
                   energies={}, vectors={}, solver_errors=[])
    return summary
