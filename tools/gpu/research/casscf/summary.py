"""Summarize the monomer test. Only compare complete, matching macro intervals."""
import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark import STEP_ENERGY_ATOL_EH, STEP_ENERGY_RTOL, check_step_energy, parse

MACRO = re.compile(r'^\s*(\d+)\s+0\s+(-[\d.]+)\s+([\d.eE+-]+)\s+([\d.]+)\s*$', re.M)


def summarize(log, timing):
    profile = re.search(r'\[CASOPT_PROF\].*', log)
    energies = re.search(r'CUDA_CASSCF energies (.*)', log)
    calls = re.search(r'CUDA_CASSCF half_transforms=(\d+) exchange_trials=(\d+)', log)
    if (timing['exit_code'] or not profile or not energies or not calls or not int(calls[2])
            or 'Second-order optimization converged.' not in log):
        raise ValueError('incomplete CASSCF calculation')
    stats = dict(re.findall(r'([\w]+)=([\d.]+)', profile[0].split(' | sigmas(')[0]))
    values = list(map(float, energies[1].split()))
    gradient = float(list(MACRO.finditer(log))[-1][3])
    if len(values) != 2 or not all(-1e5 < v < 0 for v in values) or gradient > 1.e-8:
        raise ValueError('unexpected TPE energy or gradient')
    method = float(re.search(r'METHOD: CASSCF\s+([\d.]+)', log)[1])
    ci = re.findall(r'NATIVE_CSF_FCI_DONE.*true_max_rms=([\deE+.-]+)', log)
    return dict(energy_Eh=values, gradient_rms=gradient, ci_rms=float(ci[-1]),
                method_s=method, macros=int(stats['macros']), micros=int(stats['micros']),
                solver_s=round(float(stats['total'])+float(stats['semi']), 3),
                timing=timing, half_transforms=int(calls[1]), exchange_trials=int(calls[2]),
                profile=profile[0])


def step_rows(log, name, count):
    rows = re.findall(rf'^{name} (\d+) (\S+) (\S+)$', log, re.M)
    if [int(i) for i, _, _ in rows] != list(range(count)):
        raise ValueError(f'incomplete {name} sequence')
    values = [[float(x), float(y)] for _, x, y in rows]
    if not all(math.isfinite(x) for row in values for x in row):
        raise ValueError(f'nonfinite {name}')
    return values


def compare_states(reference, candidate):
    if not reference or len(reference) != len(candidate):
        raise ValueError('unequal or empty macro sequences')
    result = {}
    for name, projection in [('states', lambda x, y: (x, y)), ('gap', lambda x, y: (y-x,))]:
        checks = [check_step_energy(a, b) for r, c in zip(reference, candidate)
                  for a, b in zip(projection(*r), projection(*c))]
        result[name] = dict(errors_Eh=[v['error'] for v in checks],
                            failed=sum(v['failed'] for v in checks),
                            abs_fallback=sum(v['abs_fallback'] for v in checks))
    return result


def norm_check(error, scale):
    if not (0 <= error < math.inf and 0 <= scale < math.inf):
        raise ValueError('invalid tensor norm')
    failed = int(error > max(1.e-12, 1.e-12*scale))
    return dict(scale=scale, error=error, failed=failed,
                abs_fallback=int(not failed and error > 1.e-12*scale))


def white_samples(log):
    rows = re.findall(r'^PROBE_DF_SAMPLE (\d+) (\d+) (\S+) (\S+)$', log, re.M)
    if len(rows) != 24 or len({(i, j) for i, j, _, _ in rows}) != 24:
        raise ValueError('missing or duplicated whitening samples')
    checks = [dict(mu=int(i), nu=int(j), **norm_check(float(e), float(s))) for i, j, e, s in rows]
    return dict(columns=checks, failed=sum(v['failed'] for v in checks),
                abs_fallback=sum(v['abs_fallback'] for v in checks))


def host_df_schedule(log, enabled):
    lines = [line.strip() for line in log.splitlines() if 'CUDA_HOST_DF' in line]
    if not lines:
        return None  # Older builds, serial setup or a runtime fallback.
    record, = lines
    match = re.fullmatch(r'CUDA_HOST_DF overlapped=(\d+) tasks=(\d+) wait_s=(\S+)', record)
    if not match or not enabled:
        raise ValueError('unexpected CUDA_HOST_DF record')
    done, total, wait = int(match[1]), int(match[2]), float(match[3])
    if not 0 <= done <= total or not math.isfinite(wait) or wait < 0:
        raise ValueError('invalid CUDA_HOST_DF counters')
    return dict(overlapped=done, tasks=total, wait_s=wait)


def short_run(folder):
    log = (folder/'run.log').read_text()
    timing = json.loads((folder/'time.json').read_text())
    data = json.loads((folder/'input.json').read_text())
    molecule, hf, cas = data['bagel']
    # Allow a scheduling-only A/B comparison. Keep the physical inputs,
    # integral provider, precision options and solver settings identical.
    overlap = molecule.get('gpu', {}).pop('overlap_cas_df', True)
    mode = cas.pop('probe_cas', 'default')
    host_df = cas.pop('probe_host_df', None)
    if host_df is not None:
        if host_df not in ('cpu', 'gpu') or f'PROBE_HOST_DF {host_df}' not in log or mode != 'default':
            raise ValueError('unexpected host DF control')
        if 'PackedWhitenedDF built' not in log:
            raise ValueError('missing shared host layout')
        mode = 'cpu' if host_df == 'cpu' else 'default'
    scf = parse(log, True, False)
    count = cas['maxiter']
    if (timing['exit_code'] or not 1 <= count <= 10 or scf['residual'] >= hf['thresh']
            or 'Convergence not reached!' not in log or cas['nstate'] != 2
            or not cas['conv_ignore'] or 'ROT_CHECK' in log):
        raise ValueError(f'invalid short run in {folder}')
    line, = re.findall(r'\[CASOPT_PROF\].*', log)
    timers, sigmas = line.split(' | sigmas(')
    profile = {k: float(v) for k, v in re.findall(r'(\w+)=([\d.]+)', timers)}
    calls = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', sigmas)}
    for key in ('macros', 'micros'):
        calls[key] = int(profile.pop(key))
    if calls['macros'] != count or not calls['micros']:
        raise ValueError('unexpected workload')
    energies = step_rows(log, 'STEP_RESULT', count)
    rms = step_rows(log, 'STEP_RMS', count)
    sections = log.split('Convergence not reached!', 1)[0].split('\nSTEP_RMS ')[1:]
    calls['micro_by_macro'] = [s.count('res :') + s.count('detected indefinite curvature')
                               for s in sections]
    if len(sections) != count or sum(calls['micro_by_macro']) != calls['micros']:
        raise ValueError('inconsistent micro counts')
    solved = re.findall(r'NATIVE_CSF_FCI_DONE roots=2 iterations=(\d+) true_max_rms=(\S+) threshold=(\S+)', log)
    if len(solved) < count or any(float(val) != row[1] or not 0 <= row[1] <= float(tol)
                                  for (_, val, tol), row in zip(solved, rms)):
        raise ValueError('missing or unconverged CI root')
    calls['ci_iterations'] = [int(t[0]) for t in solved[:count]]
    methods = {k: float(v) for k, v in re.findall(r'METHOD: (MOLECULE|HF|CASSCF)\s+([\d.]+)', log)}
    if len(methods) != 3:
        raise ValueError('incomplete method timing')
    out = dict(backend='packed_'+host_df if host_df else mode,
               wall_s=round(timing['wall_seconds'], 4), peak_MiB=timing['peak_MiB'],
               method_s=methods, profile_s=profile, calls=calls, states_Eh=energies,
               orbital_rms=[v[0] for v in rms], ci_rms=[v[1] for v in rms])
    schedule = host_df_schedule(log, overlap)
    if schedule is not None:
        out['host_df_schedule'] = schedule
    if cas.get('probe_white_check'):
        out['white_check'] = white_samples(log)
    if mode == 'cpu':
        if 'CUDA_CASSCF' in log or 'PackedWhitenedDF built' not in log:
            raise ValueError('missing CPU packed path')
    else:
        label = {'default': 'OzakiII-18 trial_moduli=13', 'native': 'FP64'}[mode]
        if 'CUDA_CASSCF ' + label not in log:
            raise ValueError('unexpected CAS backend')
        if 'PROBE_WHITE FP64' in log:
            out['backend'] = 'native_white'
        if 'PROBE_ACTIVE packed' in log:
            if log.count('PROBE_ACTIVE packed') != count:
                raise ValueError('incomplete packed active control')
            out['backend'] += '+packed_active'
        (halves, trials), = re.findall(r'CUDA_CASSCF half_transforms=(\d+) exchange_trials=(\d+)', log)
        calls.update(half_transforms=int(halves), exchange_trials=int(trials))
        if calls['micros'] != calls['exchange_trials']:
            raise ValueError('incomplete HVP count')
        half = re.findall(r'CAS_FCI_HALF raw_s=(\S+) wait_s=(\S+)', (folder/'casscf.log').read_text())
        if len(half) != count:
            raise ValueError('incomplete active half timings')
        out['active_half_s'] = [list(map(float, pair)) for pair in half]
        detail, = re.findall(r'CUDA_CAS_PROFILE (.*)', log)
        out['response'] = {k: float(v) for k, v in re.findall(r'(\w+)=(\S+)', detail)}
    return data, (scf['energy'], scf['residual'], scf['iterations']), out


def read_snapshot(path):
    """Load one benchmark-only, native-endian macro0.bin (requires NumPy)."""
    import numpy as np
    result = {}
    names = ('coeff core_energy core_fock mo1e mo2e rdm1 rdm2 natural L_AA '
             'active_fock qxr orbital_gradient denom step updated_coeff')
    with path.open('rb') as stream:
        for name in names.split():
            key, length = stream.readline().split()
            count = int(length)
            if key.decode() != name or not 0 < count <= (path.stat().st_size-stream.tell())//8:
                raise ValueError(f'invalid snapshot {name}')
            result[name] = np.fromfile(stream, dtype='=f8', count=count)
            if not np.isfinite(result[name]).all():
                raise ValueError(f'nonfinite snapshot {name}')
        if stream.read(1):
            raise ValueError('trailing snapshot data')
    return result


def tensor_check(x, y):
    import numpy as np
    if x.shape != y.shape:
        raise ValueError('snapshot dimensions differ')
    norm = np.linalg.norm
    return norm_check(float(norm(x-y)), float(max(norm(x), norm(y))))


def active_integrals(row):
    """Rotate the CI pair matrix to natural orbitals before comparing it with L^T L."""
    import numpy as np
    a = math.isqrt(row['natural'].size)
    u = row['natural'].reshape((a, a), order='F')
    i, j = np.indices((a, a))
    hi = np.maximum(i, j)
    ij = (hi*(hi+1)//2 + np.minimum(i, j)).ravel(order='F')
    ci = row['mo2e'].reshape((a*(a+1)//2, -1), order='F')[np.ix_(ij, ij)]
    rotation = np.kron(u, u)
    factors = row['L_AA'].reshape((-1, a*a), order='F')
    return tensor_check(rotation.T @ ci @ rotation, factors.T @ factors)


def compare_snapshots(ref, test, c):
    """Align signs of corresponding natural orbitals, without mixing or permuting them."""
    import numpy as np
    a = math.isqrt(ref['natural'].size)
    n = math.isqrt(ref['coeff'].size)
    v = n-c-a
    signs = np.where((ref['natural']*test['natural']).reshape(a, a).sum(axis=1) < 0, -1., 1.)
    aligned = test.copy()
    if np.any(signs < 0):
        columns = np.r_[np.ones(c), signs, np.ones(v)]
        rot = np.r_[np.repeat(signs, c), np.repeat(signs, v), np.ones(c*v)]
        for name, phase in [('natural', signs), ('updated_coeff', columns),
                            ('L_AA', np.kron(signs, signs)), ('qxr', signs)]:
            aligned[name] = (test[name].reshape(len(phase), -1)*phase[:, None])
        aligned['qxr'] *= columns
        for name in ('step', 'orbital_gradient'):
            aligned[name] = test[name]*rot
    objects = {k: tensor_check(ref[k], aligned[k].ravel()) for k in ref}
    return dict(objects=objects, phase_flips=int(sum(signs < 0)),
                failed=sum(v['failed'] for v in objects.values()),
                abs_fallback=sum(v['abs_fallback'] for v in objects.values()))


def short_report(paths):
    runs = {}
    first = None
    for path in paths:
        data, hf, current = short_run(path)
        if not runs:
            config, common, baseline = data, hf, current
        if config != data or common != hf or path.name in runs:
            raise ValueError('different fixtures, HF results or duplicate run names')
        if runs:
            current['vs_first'] = compare_states(baseline['states_Eh'], current['states_Eh'])
        cas = data['bagel'][-1]
        if cas.get('probe_dump'):
            snapshot = read_snapshot(path/'macro0.bin')
            current['active_eri'] = active_integrals(snapshot)
            if runs:
                current['vs_first']['macro0'] = compare_snapshots(first, snapshot, cas['nclosed'])
            else:
                first = snapshot
        runs[path.name] = current
    return dict(step_energy_rtol=STEP_ENERGY_RTOL, step_energy_atol_Eh=STEP_ENERGY_ATOL_EH,
                tensor_rtol=1e-12, tensor_atol=1e-12, common_hf=dict(energy_Eh=common[0], rms=common[1],
                iterations=common[2]), reference=paths[0].name, runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
        epilog='For truncated calculations, use --short REFERENCE_DIR RUN_DIR [RUN_DIR ...].')
    if '--short' in sys.argv:
        parser.add_argument('--short', nargs='+', type=Path, metavar='RUN_DIR')
        paths = parser.parse_args().short
        if len(paths) < 2:
            parser.error('supply the reference and at least one candidate')
        report = short_report(paths)
        print(json.dumps(report, indent=2, allow_nan=False))
        raise SystemExit(any(r.get('active_eri', {}).get('failed') or r.get('white_check', {}).get('failed') or
                             any(v['failed'] for v in r.get('vs_first', {}).values())
                             for r in report['runs'].values()))
    parser.add_argument('log', type=Path)
    parser.add_argument('timing', type=Path)
    args = parser.parse_args()
    report = summarize(args.log.read_text(), json.loads(args.timing.read_text()))
    print(json.dumps(report, indent=2, allow_nan=False))
