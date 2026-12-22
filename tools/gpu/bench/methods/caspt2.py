"""SS-SR XMS with a standalone SMITH step or a nested analytic response."""
import re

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


def parse(text, result, cas, blocks):
    roots = cas['nstate']
    smith = cas.get('smith', blocks[-1])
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
    residuals = records(text.partition('CASPT2_ENERGY_FULLPREC')[0], 'CASPT2_GPU_RESIDUAL')
    active = {(r['state'], r['steps']) for r in residuals
              if r.get('phase') != 'lambda' and r['reason'] == 'none'}
    result['coverage']['gpu_amplitude_states'] = [r['state'] for r in states
        if r.get('gpu_steps') == r['iters'] and (r['state'], r['iters']) in active]
    for tag in ('FOCK', 'K2EXT', 'RDM'):
        data = records(text, 'CASPT2_GPU_' + tag)
        result['coverage'][tag.lower()] = sorted({d['backend'] for d in data}) if data else ['cpu']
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
        gpu = sum(r.get('gpu_steps', 0) == r['iters'] for r in solved)
        result['coverage'].update(gpu_lambda_steps=sum(r.get('gpu_steps', 0) for r in solved),
                                  gpu_lambda_rhs=gpu, skipped_lambda_rhs=len(skipped),
                                  host_lambda_rhs=sum(not r.get('gpu_steps', 0) for r in solved),
                                  mixed_lambda_rhs=sum(0 < r.get('gpu_steps', 0) < r['iters'] for r in solved))
    result['work']['lambda_batch'] = batch
