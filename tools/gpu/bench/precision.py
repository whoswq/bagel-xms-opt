"""Audit measured GPU arithmetic separately from backend selection and convergence."""
from .cases import HF_METHODS


def _counts(row, *keys):
    return all(isinstance(row.get(k), int) and row[k] >= 0 for k in keys)


def precision_errors(scope, precision, method, *, native_reference=False):
    """Audit the current profiles. Native products are legal in every profile."""
    iteration = 0 if native_reference else {'fast': 14, 'accurate': 18, 'fp64': 0}[precision]
    setup = 20 if iteration else 0
    options = scope.get('CUDA_CAS_OPTIONS', [])
    if ([r.get('precision') for r in scope.get('GPU_REQUEST', [])] != [precision] or
            [r.get('precision') for r in options] != ([] if method in HF_METHODS else [precision])):
        yield 'Missing or inconsistent GPU precision request'
    expected_preconditioner = 'adaptive' if precision == 'fast' else 'fp64'
    if (any(r.get('preconditioner') != expected_preconditioner for r in options)
            or (iteration != 14 and _used(scope, _FP32))):
        yield 'Unexpected CASSCF preconditioner'
    yield from _hf(scope, iteration)
    yield from _casscf(scope, iteration)
    yield from _pt2(scope, setup, iteration, method)
    yield from _products(scope, setup, iteration)
    if not iteration:
        yield from _native(scope, precision)


def _hf(scope, iteration):
    rhf = scope.get('rhf_ozaki_moduli', [])
    if any(s not in ('0/20/20', '20/20/20') or not iteration for s in rhf):
        yield 'Inconsistent HF setup moduli'
    # A resident solver always records its transitions, even for native FP64.
    phases = scope.get('CUDA_SCF_PHASE', [])
    final = scope.get('CUDA_SCF_PRECISION', [])
    if phases or final or scope.get('CUDA_RESIDENT_SCF') or scope.get('CUDA_SCF_ROUTE'):
        if iteration and not rhf:
            yield 'Missing HF setup moduli'
        expected = [14, 18] if iteration == 14 else [iteration]
        if ([r.get('iteration_moduli') for r in phases] != expected or
                any(r.get('orbital_moduli') not in (0, r.get('iteration_moduli')) for r in phases)):
            yield 'Missing or inconsistent HF iteration moduli'
        if (len(final) != 1 or final[0].get('final_moduli') != expected[-1] or
                final[0].get('orbital_moduli') not in (0, expected[-1]) or
                not _counts(final[0], 'final_evaluations', 'fast_evaluations') or
                not final[0]['final_evaluations'] or
                (final[0]['fast_evaluations'] > 0) != (iteration == 14)):
            yield 'Missing or inconsistent HF final evaluation'
        for row in final:
            yield from _hf_products(scope, row)
    elif rhf or (iteration and not any(r.get('stage') == 'rhf' and r.get('backend') == 'native'
                                       for r in scope.get('GPU_FALLBACK', []))):
        yield 'Missing HF phase records'


def _hf_products(scope, row):
    routes = scope.get('CUDA_SCF_ROUTE', [])
    fields = ('residual_fp64', 'natural_fp64', 'product_probes')
    if not routes and not any(k in row for k in fields):
        return  # Archived logs predate adaptive routing.
    if not _counts(row, *fields, 'fast_evaluations', 'final_evaluations',
                   'residual_moduli', 'residual_ozaki', 'natural_moduli', 'natural_ozaki'):
        yield 'Incomplete HF product counts'
        return
    evaluations = row['fast_evaluations'] + row['final_evaluations']
    residual = row['residual_ozaki'] + row['residual_fp64']
    natural = row['natural_ozaki'] + row['natural_fp64']
    spin = scope.get('CUDA_OPEN_HF', [])
    if ((residual != 3 * evaluations and not (spin and residual == 2 * evaluations)) or
            natural % 4 or natural > 4 * max(evaluations - 1, 0) or
            (natural and not any(r.get('method') == 'rohf' for r in spin))):
        yield 'Inconsistent HF product counts'
    for group in ('residual', 'natural'):
        if row[group + '_moduli'] != (18 if row[group + '_ozaki'] else 0):
            yield f'Inconsistent HF {group} moduli'
    selected = sum(r.get('moduli') == 18 for r in routes)
    committed = row['residual_ozaki'] + row['natural_ozaki']
    if len(routes) != row['product_probes'] or bool(selected) != bool(committed) or selected > committed:
        yield 'Inconsistent HF calibration counts'
    # Event times are printed with six significant digits. Allow for
    # rounding at the 10% margin when checking a committed product.
    shapes = set()
    for r in routes:
        key = tuple(r.get(k) for k in ('m', 'n', 'k', 'op', 'add'))
        if (key in shapes or not _counts(r, 'm', 'n', 'k') or min(key[:3]) <= 0 or
                r.get('op') not in ('NN', 'TN', 'NT') or r.get('add') not in (0, 1) or
                r.get('moduli') not in (0, 18) or r.get('valid') not in (0, 1) or
                not all(isinstance(r.get(k), (int, float)) and r[k] >= 0
                        for k in ('error', 'fp64_us', 'ozaki_us')) or
                (r['moduli'] and (not r['valid'] or r['error'] > 1e-12 or
                                  not 0 < r['ozaki_us'] <= 0.90001 * r['fp64_us']))):
            yield 'Invalid HF calibration'
        shapes.add(key)


def _products(scope, setup, iteration):
    for tag, keys in (('CUDA_RESIDENT_SCF', ('orbital_moduli',)), ('CUDA_METRIC', ('moduli',)),
                      ('CUDA_SPECTRAL', ('correction_moduli', 'whitening_moduli')),
                      ('CUDA_CHOLESKY', ('correction_moduli', 'whitening_moduli')),
                      ('CASPT2_GPU_K2EXT_PLAN', ('moduli',)), ('CASPT2_TABLE_FREE_RDM', ('moduli',)), ('NEVPT2_GEMM', ('moduli',)),
                      ('CAS_RESPONSE_Z_PAIRS', ('moduli', 'requested'))):
        for row in scope.get(tag, []):
            if (any(row.get(k, 0) not in (0, setup) for k in keys) or
                    ((row.get('int8_calls') or row.get('ozaki') or row.get('backend') == 'ozaki') and
                     (not setup or row.get('moduli') != setup))):
                yield f'Inconsistent {tag} moduli'
            if tag == 'CAS_RESPONSE_Z_PAIRS' and row.get('backend') in ('ozaki', 'fp64'):
                ozaki = row['backend'] == 'ozaki'
                if (row.get('moduli') != (setup if ozaki else 0)
                        or ('int8_calls' in row and bool(row['int8_calls']) != ozaki)
                        or (not row.get('requested', setup) and (ozaki or row.get('probes')))):
                    yield 'Inconsistent Z pair arithmetic'

    for tag in ('CAS_RESPONSE_Z_PAIRS', 'CAS_RESPONSE_Y', 'CAS_RESPONSE_CI', 'CASPT2_GPU_COST'):
        counters = {'int8_calls', 'fp64_calls', 'probes', 'rejected', 'slab_int8', 'slab_probes'}
        for row in scope.get(tag, []):
            if (not _counts(row, *counters.intersection(row))
                    or row.get('slab_int8', 0) > row.get('int8_calls', 0)
                    or row.get('slab_probes', 0) > row.get('probes', 0)):
                yield f'Inconsistent {tag} counters'
    for tag in ('CAS_RESPONSE_Y', 'CAS_RESPONSE_CI', 'CASPT2_GPU_COST'):
        for row in scope.get(tag, []):
            # Before the shared-input projection, CI used setup precision.
            # Keep prior plans auditable with their original policy.
            fast_product = iteration == 14 and (tag == 'CASPT2_GPU_COST' or
                                                    (tag == 'CAS_RESPONSE_CI' and 'shared' in row))
            request = row.get('requested')
            # An explicit memory cap or a native CUDA build disables graph trials.
            if tag == 'CASPT2_GPU_COST' and request == 0 and not (row.get('int8_calls') or row.get('probes')):
                continue
            if (request != (14 if fast_product else setup) or
                    (not setup and (row.get('int8_calls') or row.get('probes')))):
                yield f'Inconsistent {tag} moduli'


def _casscf(scope, iteration):
    if any(iteration != 14 or r.get('moduli') != iteration or r.get('selected') not in ('fp64', 'ozaki')
           for r in scope.get('CUDA_CI_TILED_PRODUCT', [])):
        yield 'Inconsistent tiled CI product'
    cas = scope.get('cas_precision')
    phases = scope.get('CUDA_CAS_PHASE', [])
    usage = scope.get('CUDA_CAS_USAGE', [])
    if cas == 'FP64' or not cas:
        if (phases or usage or (not cas and scope.get('casscf') == 'cuda') or
                any(scope.get(k) for k in _OZAKI_CAS)):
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
                    not _counts(row, 'ozaki_half', 'ozaki_dense')):
                yield 'Inconsistent CASSCF phase usage'
        for tag in ('CUDA_CAS_HALF', 'CUDA_CAS_GEMM', 'CUDA_CAS_ORBITAL'):
            for row in scope.get(tag, []):
                count = counts.get(row.get('phase'))
                if (not count or (tag == 'CUDA_CAS_GEMM' and row.get('selected') not in ('fp64', f'ozaki{count}'))
                        or (tag == 'CUDA_CAS_HALF' and row.get('selected', 'fp64') not in ('fp64', 'ozaki'))
                        or (tag != 'CUDA_CAS_GEMM' and row.get('mods') != count)):
                    yield f'Missing or inconsistent {tag} phase or moduli'
        for tag in ('CUDA_CAS_PROJECT', 'CUDA_CAS_REDUCE', 'CUDA_CAS_REDUCE_PROBE',
                    'CUDA_CAS_STREAM_REDUCE', 'CUDA_CAS_REUSE'):
            if any(r.get('mods') not in (iteration, 18) for r in scope.get(tag, [])):
                yield f'Inconsistent {tag} moduli'


def _pt2(scope, setup, iteration, method):
    requests = scope.get('CASPT2_GPU_REQUEST', [])
    if (method == 'xms-caspt2' and len(requests) != 1) or any(
            r.get('moduli') != setup or r.get('iteration_moduli', 0) != iteration
            or ('ozaki' in r and bool(r['ozaki']) != bool(setup)) for r in requests):
        yield 'Missing or inconsistent CASPT2 request'
    products = scope.get('CASPT2_GPU_ITERATION', [])
    residuals = scope.get('CASPT2_GPU_RESIDUAL', [])
    if [r.get('state') for r in products] != ([r.get('state') for r in residuals] if iteration else []):
        yield 'Missing or inconsistent CASPT2 iterative product records'
    for residual, row in zip(residuals, products):
        correction = row.get('correction_moduli')
        if (row.get('requested') != iteration
                or not _counts(row, 'int8_calls', 'fp64_calls', 'fp32_steps', 'correction_int8', 'correction_fp64')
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
    if fp64:  # Legacy plans have no profile verifier.
        yield from _native(scope)


_FP32 = {
    'CUDA_CI_PRECISION': ('dav_trials', 'schur_trials'),
    'CUDA_CI_TR': ('fp32_seed',),
    'CUDA_CAS_OPTIONS': ('trial_fp32', 'adaptive', 'davidson', 'schur'),
    'CUDA_CAS_ADAPTIVE': ('fp32_hvp', 'fp32_vc', 'fp32_va', 'fp32_sources'),
    'CUDA_CAS_TRIAL': ('fp32',),
}

_OZAKI_CAS = ('CUDA_CAS_ORBITAL', 'CUDA_CAS_ORBITAL_HITS', 'CUDA_CAS_PROJECT', 'CUDA_CAS_PROJECT_HITS',
              'CUDA_CAS_REDUCE', 'CUDA_CAS_REDUCE_PROBE', 'CUDA_CAS_STREAM_REDUCE', 'CUDA_CAS_REUSE',
              'CUDA_CAS_HALF', 'CUDA_CAS_GEMM')

_MIXED = {
    'CUDA_METRIC': ('moduli',),
    'CUDA_RESIDENT_SCF': ('orbital_moduli',),
    'CUDA_SPECTRAL': ('correction_moduli', 'whitening_moduli'),
    'CUDA_CHOLESKY': ('correction_moduli', 'whitening_moduli'),
    'CUDA_SCF_PHASE': ('iteration_moduli', 'orbital_moduli'),
    'CUDA_SCF_PRECISION': ('trials', 'fast_evaluations', 'final_moduli', 'orbital_moduli',
                           'residual_moduli', 'residual_ozaki', 'natural_moduli', 'natural_ozaki',
                           'product_probes'),
    'CUDA_CAS_OPTIONS': ('ozaki2',),
    'CASPT2_GPU_K2EXT_PLAN': ('moduli',),
    'CASPT2_GPU_REQUEST': ('ozaki', 'iteration_moduli', 'moduli'),
    'CASPT2_GPU_ITERATION': ('requested', 'moduli', 'int8_calls', 'fp32_steps', 'correction_moduli', 'correction_int8'),
    'CASPT2_GPU_OZAKI': ('calls',),
    'NEVPT2_GEMM': ('ozaki', 'moduli'),
    'CAS_RESPONSE_Y': ('requested', 'int8_calls', 'probes'),
    'CASPT2_GPU_COST': ('requested', 'int8_calls', 'probes'),
    'CAS_RESPONSE_CI': ('requested', 'int8_calls', 'probes', 'slab_int8', 'slab_probes'),
    'CAS_RESPONSE_Z_PAIRS': ('requested', 'moduli', 'int8_calls'),
}


def _used(scope, indicators):
    return any(r.get(k) for tag, keys in indicators.items() for r in scope.get(tag, []) for k in keys)


def _native(scope, requested='fp64'):
    if (scope.get('rhf_ozaki_moduli') or scope.get('cas_precision', 'FP64') != 'FP64' or
            any(scope.get(k) for k in (*_OZAKI_CAS, 'CUDA_CAS_PHASE', 'CUDA_CAS_USAGE')) or
            any(r.get('precision') != requested for r in scope.get('GPU_REQUEST', [])) or
            any(r.get('precision') != 'fp64' for r in scope.get('CUDA_CAS_OPTIONS', [])) or
            any(r.get('method') == 'ozaki2' for r in scope.get('CUDA_SCF_WHITEN', [])) or
            any(r.get('backend') == 'ozaki' for tag in _MIXED for r in scope.get(tag, [])) or
            _used(scope, _FP32) or _used(scope, _MIXED)):
        yield 'Unexpected low-precision arithmetic'
