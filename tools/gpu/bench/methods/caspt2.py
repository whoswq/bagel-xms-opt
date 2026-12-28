"""Standalone XMS energy or a nested analytic response."""
from collections import Counter, defaultdict
import math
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


def verify_msmr(text, states, thresholds, gpu):
    """Check ordered-pair acceptance separately from device iteration coverage."""
    n = len(states)
    require(all(row["converged"] == 1 and 0 <= row["residual"] < thresholds[i]
                for i, row in enumerate(states)), "Invalid MS-MR final residual")
    storage = records(text, "MSMR_TARGET_STORAGE")
    for row in storage:
        require(row["targets"] == row["references"] == n, "Incomplete MS-MR reference space")
    actions = records(text, "MSMR_ORTHOGONAL_ACTION")
    checks = records(text, "MSMR_RESIDUAL_VERIFY")
    solves = [r for r in gpu if r.get("stage") == "solve"]
    if actions or checks or solves:
        switches = [row["enabled"] for row in actions if "enabled" in row]
        require(len(storage) == 1 and switches in ([0], [1]), "Missing MS-MR solver mode")
        if switches == [0]:
            require(not checks and not solves and len(actions) == 1, "Inconsistent MS-MR solver mode")
            return []
        fallback = [r["state"] for r in actions if r.get("fallback") == "all_pairs"]
        refined = [r["state"] for r in actions if r.get("refine") == "all_pairs"]
        require(sorted(fallback + [r["state"] for r in checks]) == list(range(n)),
                "Missing MS-MR verification or original-equation fallback")
        device = {}
        for row in solves:
            i = row.get("state")
            if row.get("fallback") == "host":
                require(isinstance(i, int) and i in range(n) and not states[i].get("gpu_steps"),
                        "Invalid MS-MR GPU fallback")
                continue
            require(isinstance(i, int) and i in range(n) and i not in device and i not in fallback
                    and row.get("backend") == "fp64" and not row.get("failed") and "fallback" not in row
                    and row.get("reason", "none") == "none"
                    and isinstance(row.get("steps"), int)
                    and 0 < row["steps"] == states[i].get("gpu_steps") <= states[i]["iters"],
                    "Invalid MS-MR GPU solve")
            device[i] = row
        require(all(not row.get("gpu_steps") or row["state"] in device for row in states),
                "Missing MS-MR GPU solve")
        for r in checks:
            i = r["state"]
            # A stopped GPU projection can still supply a candidate. It
            # must pass the original equations within the same budget.
            solve = device.get(i, {})
            require(0 <= r["projected"] < math.inf and r["threshold"] == thresholds[i]
                    and solve.get("projected_converged", 1) == int(r["projected"] < r["threshold"])
                    and 0 <= r["all_pairs"] < math.inf, "Invalid MS-MR verification")
            # Older runs did every ordered-pair check on the host. A device
            # projection alone is not evidence of a device residual check.
            backend = r.get("backend", "host")
            require(backend in ("fp64", "host"), "Unknown MS-MR verification backend")
            if backend == "fp64":
                count = r.get("corrections")
                first = r.get("first", -1)
                require(solve and isinstance(count, int) and 0 <= count < solve["steps"]
                        and 0 <= first < math.inf and r["all_pairs"] < r["threshold"]
                        and (r["projected"] < r["threshold"] <= first if count
                             else first == r["all_pairs"]),
                        "Invalid MS-MR device corrections")
            if solve:
                require((solve["steps"] < states[i]["iters"]) == (r["all_pairs"] >= r["threshold"]),
                        "Inconsistent MS-MR refinement iterations")
            if r["all_pairs"] < r["threshold"]:
                require(r["all_pairs"] == states[i]["residual"],
                        "MS-MR final residual differs from verification")
        require(sorted(refined) == sorted(r["state"] for r in checks if r["all_pairs"] >= r["threshold"]),
                "Missing or unexpected MS-MR refinement")
    return checks


def _solve_routes(rows, residuals, subspaces, msmr=()):
    """gpu_steps can also count a device subspace inside a host residual solve."""
    def completed(records):
        return Counter((r['state'], r['steps']) for r in records
                       if r.get('phase') != 'lambda' and r['reason'] == 'none' and not r.get('failed'))

    full, partial = completed(residuals), completed(subspaces)
    joint = defaultdict(list)
    for row in msmr:
        if row.get('stage') == 'solve':
            joint[row.get('state')].append(row)
    routes = defaultdict(list)
    for row in rows:
        steps = row.get('gpu_steps')
        key = row['state'], steps
        if steps == 0:
            route = 'host'
        elif row['state'] in joint:
            candidates = joint[row['state']]
            solve = candidates[0]
            route = 'unreported'
            if (len(candidates) == 1 and solve.get('backend') == 'fp64'
                    and not solve.get('failed') and solve.get('reason', 'none') == 'none'
                    and isinstance(steps, int) and 0 < steps == solve.get('steps') <= row['iters']):
                route = 'gpu' if steps == row['iters'] else 'mixed'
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
    amplitudes = text.partition('CASPT2_ENERGY_FULLPREC')[0]
    before = Counter(re.findall(r'^[ \t]*(CASPT2_GPU_RESIDUAL|CASPT2_GPU_SUBSPACE)[ \t]+',
                                amplitudes, re.M))
    residuals = resources.get('CASPT2_GPU_RESIDUAL', [])
    subspaces = resources.get('CASPT2_GPU_SUBSPACE', [])
    nr, ns = before['CASPT2_GPU_RESIDUAL'], before['CASPT2_GPU_SUBSPACE']
    msmr = records(amplitudes, 'MSMR_GPU')
    if msmr or 'MSMR_TARGET_STORAGE' in amplitudes or 'MSMR_ORTHOGONAL_ACTION' in amplitudes:
        thresholds = [limits['T', i] if limits else smith['thresh'] for i in range(roots)]
        checks = verify_msmr(amplitudes, states, thresholds, msmr)
        result['work']['msmr_verification'] = checks
        for key, backend in (('gpu', 'fp64'), ('host', 'host')):
            scope[key + '_msmr_verification_states'] = sorted(
                r['state'] for r in checks if r.get('backend', 'host') == backend)
    routes = _solve_routes(states, residuals[:nr], subspaces[:ns], msmr)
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
