"""Verify open-shell HF device work in standalone and multireference runs."""
from ..timings import require


def gpu_evidence(observed, row, method, precision, verify=False):
    scope = observed['coverage']
    plan = scope.get('CUDA_OPEN_HF', [])
    result = {}
    require(len(plan) == 1, 'Expected one open-shell GPU plan')
    backend = result['backend'] = plan[0]
    require(backend['method'] == method and backend['jk'] == 'cuda' and
            backend['precision'] == precision and backend['scf'] == ('host' if verify else 'device'),
            'Unexpected open-shell GPU plan')
    require(not any(r.get('stage') == method for r in scope.get('GPU_FALLBACK', [])),
            'Unexpected open-shell GPU fallback')
    spins = [(row['nalpha'], 1)]
    if row['nbeta']:
        spins.append((row['nbeta'], 0))
    evaluations = row['iterations']
    if verify:
        require(not any(scope.get(k) for k in ('CUDA_RESIDENT_SCF', 'CUDA_SCF_PRECISION', 'CUDA_SCF_PHASE')),
                'Operator checks require host-controlled SCF')
        checks = result['operator_checks'] = observed['operator_checks']
        expected = {'S', 'T', 'V', 'metric', '3c', 'J', 'K', 'F', 'F_alpha', 'F_beta'}
        require(len(checks) == len(expected) and {op['item'] for op in checks} == expected,
                'Incomplete or duplicate operator checks')
    else:
        require(len(scope.get('CUDA_RESIDENT_SCF', [])) == 1, 'Expected one resident SCF session')
        result['resident'] = scope['CUDA_RESIDENT_SCF'][0]
        traffic = observed['resources'].get('CUDA_SCF_TRANSFERS', [])
        require(len(traffic) == 1, 'Missing resident transfer statistics')
        result['transfers'] = traffic[0]
        # On this small test all planes and history fit. Only SCFStep and
        # solver status scalars may return during the iteration loop.
        require(traffic[0]['iteration_h2d'] == 0 and
                0 < traffic[0]['iteration_d2h'] < 8 * result['resident']['n']**2 and
                traffic[0]['diis_mapped_read_bytes'] == traffic[0]['diis_mapped_write_bytes'] == 0,
                'Unexpected resident SCF matrix transfers')
        reference = scope.get('CUDA_OPEN_REFERENCE', [])
        if row['converged']:
            require(len(reference) == 1 and all(reference[0][key] == 'device' for key in ('natural', 'rdm', 'spin'))
                    and row['nalpha'] <= reference[0]['rank'] <= row['nalpha'] + row['nbeta'],
                    'Invalid open-shell reference')
            result['reference'] = reference[0]
        else:
            require(not reference, 'Unconverged SCF exported a reference')
        final = result['precision'] = scope['CUDA_SCF_PRECISION'][0]
        evaluations = final['fast_evaluations'] + final['final_evaluations']
        # Fast mode can recompute the same density when switching to 18 moduli.
        require(0 <= evaluations - row['iterations'] <= int(precision == 'fast'),
                'Inconsistent SCF evaluation count')
        result['routes'] = scope.get('CUDA_SCF_ROUTE', [])
        require(final['residual_ozaki'] + final['residual_fp64'] == (1 + len(spins)) * evaluations,
                'Unexpected residual GEMM count')
        # The final reference export occurs after the iteration counters.
        expected = 4 * (row['iterations'] - 1) if method == 'rohf' else 0
        require(final['natural_ozaki'] + final['natural_fp64'] == expected,
                'Unexpected natural orbital GEMM count')

    # The atomic guess is outside jk_calls. Each density then needs J and
    # K_alpha, followed by K_beta alone when beta is occupied.
    calls = observed['resources'].get('CUDA_JK', [])
    require(len(calls) == row['jk_calls'] + 1 and row['jk_calls'] == len(spins) * evaluations,
            'Incomplete CUDA J/K history')
    require(calls[0]['coulomb'] == 1 and
            all((op['rank'], op['coulomb']) == spins[i % len(spins)]
                for i, op in enumerate(calls[1:])), 'Incorrect spin contractions')
    return result
