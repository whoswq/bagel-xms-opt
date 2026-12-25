"""SS-SR XMS with a standalone SMITH step or a nested analytic response."""
from collections import Counter, defaultdict
import re

from ..cases import CASES
from ..timings import records, ordered, require


def attach(blocks, cas, cfg, backend, reuse_df):
    options = dict(cfg['smith_opt'])
    if backend == 'gpu':
        options.update(cfg['gpu'], reuse_df=reuse_df)
    if blocks[-1]['title'] == 'forces':
        cas.update(title='caspt2', smith_opt=options, smith=dict(cfg['smith']))
    else:
        blocks.append(dict(title='smith', ci_basis=cas['ci_basis'], csf_table=cas['csf_table'],
                           smith_opt=options, **cfg['smith']))


def _solve_routes(rows, residuals, subspaces):
    """gpu_steps can also count a device subspace inside a host residual solve."""
    def completed(records):
        return Counter((r['state'], r['steps']) for r in records
                       if r.get('phase') != 'lambda' and r['reason'] == 'none' and not r.get('failed'))

    full, partial = completed(residuals), completed(subspaces)
    routes = defaultdict(list)
    for row in rows:
        steps = row.get('gpu_steps')
        key = row['state'], steps
        if steps == 0:
            route = 'host'
        elif steps == row['iters'] and full[key]:
            route = 'gpu'
        elif steps and (partial[key] or steps < row['iters']):
            route = 'mixed'
        else:
            route = 'unreported'
        routes[route].append(row['state'])
        # Repeated derivative targets may have identical state/iteration
        # labels. Never use the same successful record for two solves.
        for counts in (full, partial):
            if counts[key]:
                counts[key] -= 1
    return routes


def parse(text, result, cas, blocks):
    roots = cas['nstate']
    smith = cas.get('smith', blocks[-1])
    if 'rohf' in result['energies'] and 'active_guess' in result:
        core = CASES[result['case']]['frozen'] if smith['frozen'] else 0
        frozen = re.findall(r'^[ \t]*\* freezing (\d+) orbitals?[ \t]*$', text, re.M)
        closed = result['active_guess']['nclosed'] - core
        require(closed >= 0 and frozen == ([str(core)] if core else []), 'Incorrect frozen core')
        result['work']['correlated_closed'] = closed
    states = ordered(text, 'CASPT2_STATE', roots)
    result['work']['amplitudes'] = states
    result['work']['amplitude_iterations'] = sum(r['iters'] for r in states)
    limits = {}
    for row in result['effective_thresholds']['CASPT2_RESIDUAL_TARGET']:
        key = row['kind'], row['state']
        require(row['input'] == smith['thresh'] and 0 < row['effective'] <= row['input']
                and row['state'] in range(roots), 'Invalid PT2 threshold')
        require(limits.setdefault(key, row['effective']) == row['effective'],
                'Inconsistent PT2 threshold')

    def converged(row, kind):
        # Legacy outputs predate the per-solver diagnostic.
        threshold = limits[kind, row['state']] if limits else smith['thresh']
        return (row['converged'] == 1 and 0 <= row['residual'] <= threshold
                and 0 < row['iters'] <= smith['maxiter'])

    # Sequential adjoints issue unlabelled residual rows after the spectrum.
    # Split the already parsed counters there. Labelled batch attempts have
    # separate acceptance records and cannot certify a sequential retry.
    scope, resources = result['coverage'], result['resources']
    before = Counter(re.findall(r'^[ \t]*(CASPT2_GPU_RESIDUAL|CASPT2_GPU_SUBSPACE)[ \t]+',
                                text.partition('CASPT2_ENERGY_FULLPREC')[0], re.M))
    residuals = resources.get('CASPT2_GPU_RESIDUAL', [])
    subspaces = resources.get('CASPT2_GPU_SUBSPACE', [])
    nr, ns = before['CASPT2_GPU_RESIDUAL'], before['CASPT2_GPU_SUBSPACE']
    routes = _solve_routes(states, residuals[:nr], subspaces[:ns])
    for key in ('gpu', 'host', 'mixed', 'unreported'):
        scope[key + '_amplitude_states'] = routes[key]
    for tag in ('FOCK', 'K2EXT', 'RDM'):
        data = (resources if tag == 'RDM' else scope).get('CASPT2_GPU_' + tag, [])
        scope[tag.lower()] = sorted({d['backend'] for d in data}) if data else ['cpu']
    require(all(converged(row, 'T') for row in states), 'amplitude residuals')
    result['energies']['xms'] = [r['E'] for r in ordered(text, 'CASPT2_ENERGY_FULLPREC', roots)]
    if blocks[-1]['title'] != 'forces':
        return
    targets = len(blocks[-1]['grads'])
    rhs = roots * targets
    result['work']['lambda_rhs'] = rhs
    batch = 'lambda_batch solved' in text and 'lambda_batch fell back' not in text
    if batch:
        summary, = re.findall(r'lambda_batch solved K=(\d+) targets \((\d+) states, .*?'
                              r'op_calls=(\d+), spectators=(\d+), krylov_zero=(\d+)\)', text)
        count, nstate, calls, spectators, zero = map(int, summary)
        require((count, nstate) == (targets, roots), 'Wrong lambda batch shape')
        attempts = records(text, 'CASPT2_GPU_LAMBDA')
        accepted = [r for r in attempts if r['accepted']]
        require(all(r['state'] in range(roots) and r['target'] in range(targets) and
                    r['steps'] > 0 and r['accepted'] in (0, 1) for r in attempts), 'Invalid GPU lambda label')
        require(len({(r['state'], r['target']) for r in accepted}) == len(accepted)
                and len(accepted) + spectators + zero <= rhs, 'Invalid lambda coverage')
        require(all(0 <= r['residual'] < r['threshold'] <= smith['thresh'] for r in accepted),
                'GPU lambda residuals')
        # op_calls includes host residual audits. It need not equal GPU iteration counts.
        result['work'].update(lambda_gpu=attempts, lambda_batch_calls=calls,
                              lambda_spectators=spectators, lambda_krylov_zero=zero)
        result['coverage'].update(gpu_lambda_rhs=len(accepted), gpu_lambda_steps=sum(r['steps'] for r in accepted),
                                  skipped_lambda_rhs=spectators + zero,
                                  host_lambda_rhs=rhs - len(accepted) - spectators - zero)
        require(text.count('lambda_batch cache hit for target=') == targets, 'incomplete lambda batch')
    else:
        solved = records(text, 'CASPT2_LAMBDA_STATE')
        skipped = records(text, 'CASPT2_LAMBDA_SKIP')
        require(sorted(r['state'] for r in solved + skipped) == sorted(list(range(roots))*targets),
                'incomplete sequential lambda states')
        require(all(converged(r, 'lambda') for r in solved), 'lambda residuals')
        require(all(r['reason'] in ('spectator', 'schur_source', 'source')
                    and 0 <= r['source_rms_bound'] <= smith['thresh'] for r in skipped), 'lambda skips')
        result['work'].update(lambda_states=solved, lambda_skips=skipped,
                              lambda_iterations=sum(r['iters'] for r in solved))
        routes = _solve_routes(solved, residuals[nr:], subspaces[ns:])
        scope.update(gpu_lambda_steps=sum(r.get('gpu_steps', 0) for r in solved), skipped_lambda_rhs=len(skipped))
        for key in ('gpu', 'host', 'mixed', 'unreported'):
            scope[key + '_lambda_rhs'] = len(routes[key])
    result['work']['lambda_batch'] = batch
