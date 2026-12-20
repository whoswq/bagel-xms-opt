#!/usr/bin/env python3
"""Generate the TPE input or compare converged fast paths against both D endpoints."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDY/'abcd'), str(STUDY/'stability')]
from overlap import Snapshot, Trajectory, array, compare
from summary import difference, energies, TOL
from symmetry import representation


def inputs(cumulative):
    spec = json.loads((STUDY/'energy_suite.json').read_text())['ta']['input']
    gpu = spec[0]['gpu']
    gpu.update(reference_metric=False, metric_inverse='spectral',
               reuse_cas_df=True, ozaki2_metric_moduli=20)
    if cumulative:
        gpu['cumulative_recovery'] = True
    return {'bagel': spec}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def match(pattern, log):
    found, = re.findall(pattern, log)
    return found


def trajectory(folder, root, cas):
    traj = Trajectory(folder, root, cas)
    if not traj.final:
        raise ValueError(f'Expected a converged trajectory in {folder}')
    return traj


def endpoint(traj, ops):
    n, c = len(traj.root), traj.closed
    final = traj.read('final')
    mo = array(traj.directory/'final.mo', (n, c+traj.nact))
    return {key: Snapshot(traj.root @ (op @ mo), final.ci.copy(), traj.strings).normalized(c)
            for key, op in ops.items()}


def alignment(ref, snaps, closed):
    matches = {k: compare(ref, snap, closed) for k, snap in snaps.items()}
    best = max(matches, key=lambda k: sum(np.diag(matches[k]['abs_overlap'])**2))
    return dict(best=best, fixed=matches['I'], aligned=matches[best])


def macro_energies(log):
    return [energies(a, b) for a, b in re.findall(
        r'ABCD_MACRO iter=\d+ radius=\S+ energy0=(\S+) energy1=(\S+)', log)]


def profile(log):
    line = match(r'\[CASOPT_PROF\] (.+)', log)
    tables = dict(re.findall(r'(\w+)=([\d.]+)s\b', line))
    return {key: float(tables[key]) for key in
            ('setup', 'fci_xform', 'fci_rdm', 'fock_q', 'metric', 'denom', 'micro', 'upd', 'total', 'semi')}


def analyze(base, h, runs):
    mol, _, cas = inputs(False)['bagel']
    s = array(base/'rhf/overlap.bin', (778, 778))
    root = np.linalg.cholesky(s).T
    ops, _ = representation(mol['geometry'], s, array(h, s.shape))
    ds = json.loads((STUDY/'abcd/results.json').read_text())['runs']
    refs, records = {}, {}
    for side in ('cpu', 'gpu'):
        path = base/side/'D'
        ref = ds[side+'-D']
        if ref['log_sha256'] != digest(path/'run.log'):
            raise ValueError(f'Control log mismatch for {path}')
        refs[side] = trajectory(path, root, cas)
        records[side] = macro_energies((path/'run.log').read_text())
    out = dict(energy_atol_Eh=TOL, H_sha256=digest(h), S_sha256=digest(base/'rhf/overlap.bin'),
               runs={})
    for folder in runs:
        data = json.loads((folder/'input.json').read_text())
        log = (folder/'run.log').read_text()
        traj = trajectory(folder, root, cas)
        n, rms, a, b = match(r'CAS_FINAL (\d+) (\S+) (\S+) (\S+)', log)
        macro, micro, x, y = match(r'ABCD_FINAL macro=(\d+) micro=(\d+) energy0=(\S+) energy1=(\S+)', log)
        final = energies(a, b)
        steps = macro_energies(log)
        if (int(macro) != len(steps) or len(steps) != int(n)+1 or steps[-1] != final
                or not 0 <= float(rms) < cas['thresh'] or log.count('ABCD_MICRO ') != int(micro)
                or 'CUDA_CI_PLAN' not in log or 'CUDA_CAS_LEASE ' not in log
                or 'failed=0' not in match(r'CUDA_CAS_ERI (.+)', log)):
            raise ValueError(f'Invalid solver or CASSCF data in {folder}')
        fixed = 'abcd_mo' in data['bagel'][-1]
        sha = digest(folder/'initial.bin')
        stats = dict(fixed_initial=fixed, initial_sha256=sha, log_sha256=digest(folder/'run.log'),
                     input_sha256=digest(folder/'input.json'), final_mo_sha256=digest(folder/'snapshots/final.mo'),
                     final_ci_sha256=digest(folder/'snapshots/final.ci'), macro=int(macro), micro=int(micro),
                     rejected=sorted(traj.rejected), orbital_rms=float(rms), final=final, after_semi=energies(x, y),
                     last_step_Eh=difference(steps[-2], final), profile_s=profile(log),
                     method_s={k: float(v) for k,v in re.findall(r'\* METHOD: (\w+)\s+([\d.]+)', log)},
                     guard_macro=dict(Counter(re.findall(r'CUDA_CAS_PRECISION macro=\d+ reason=(\w+)', log))),
                     adaptive=match(r'CUDA_CAS_ADAPTIVE (.+)', log),
                     ci=match(r'CUDA_CI_PRECISION (.+)', log), ci_calls=match(r'CUDA_CI (rows=.+)', log),
                     eri=match(r'CUDA_CAS_ERI (.+)', log), lease=match(r'CUDA_CAS_LEASE (.+)', log),
                     hvp=match(r'CUDA_CAS_PROFILE (.+)', log), vs={})
        if fixed:
            test = data['bagel'][-1]
            stats['cumulative_recovery'] = test['casscf_opt']['gpu'].get('cumulative_recovery', False)
            if any(test[k] != value for k, value in cas.items() if k != 'casscf_opt'):
                raise ValueError('CASSCF settings differ from the original TPE input')
            if (sha != ds['gpu-D']['reordered_digest'] or
                    any(ds['gpu-D'][k] not in log for k in ('rhf_sha256', 'j_digest', 'b_digest'))):
                raise ValueError('Mismatched fixed input')
            stats['spectral'] = match(r'ABCD_METRIC (.+)', log)
            stats['correction'] = match(r'ABCD_CORRECTION (.+)', log)
            stats['rhf_Eh'] = data['bagel'][-1]['abcd_energy']
            if stats['rhf_Eh'] != ds['gpu-D']['rhf_energy']:
                raise ValueError('Wrong RHF energy for fixed input')
            stats['df_prepare_s'] = float(match(r'ABCD_PREPARE seconds=([\d.]+)', log))
        else:
            cumulative = data['bagel'][0]['gpu'].get('cumulative_recovery', False)
            if data != inputs(cumulative) or (folder/'exit.txt').read_text().strip() != '0':
                raise ValueError('Wrong full input or process status')
            for token in ('CUDA_CAS_SPECTRAL representation=whitened metric=identity moduli=20',
                          'reuse_whitened=1 raw_host_bytes=0', 'host_copy=0 prewhitened=1',
                          'CUDA_SPECTRAL correction_moduli=20', 'CUDA_METRIC source=cuda method=spectral'):
                if token not in log:
                    raise ValueError('Missing spectral handoff evidence: '+token)
            energy, residual, count = match(r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)', log)
            if not 0 <= float(residual) < data['bagel'][1]['thresh']:
                raise ValueError('RHF failed')
            stats.update(rhf_Eh=float(energy), rhf_residual=float(residual), rhf_iterations=int(count),
                         cumulative_recovery=cumulative, scf=match(r'CUDA_SCF_PRECISION (.+)', log),
                         spectral=match(r'CUDA_METRIC (.+)', log), correction=match(r'CUDA_SPECTRAL (.+)', log),
                         handoff=match(r'CUDA_HANDOFF (.+)', log))
        stat = folder/('time.txt' if fixed else 'run.time')
        wall, rss = stat.read_text().split()
        stats.update(wall_s=float(wall), rss_KiB=int(rss))
        snaps = endpoint(traj, ops)
        for side, reference in refs.items():
            ref = ds[side+'-D']
            delta = difference(ref['final'], final)
            if not fixed:
                delta['rhf'] = stats['rhf_Eh']-ref['rhf_energy']
            common = [difference(u,v) for u,v in zip(records[side],steps)]
            common_steps = set(range(len(common))) - traj.rejected - reference.rejected
            worst = max(sorted(common_steps), key=lambda i: abs(common[i]['gap']))
            stats['vs'][side+'-D'] = dict(
                delta_Eh=delta, delta_SA_Eh=(delta['E0']+delta['E1'])/2,
                failed=sum(abs(x)>TOL for x in delta.values()), abs_fallback=0,
                step0_Eh=common[0], worst_common_gap_Eh=common[worst]['gap'], worst_macro=worst,
                initial=compare(reference.read(0), traj.read(0), cas['nclosed']),
                at_worst_gap=compare(reference.read(worst), traj.read(worst), cas['nclosed']),
                final=alignment(reference.read('final'), snaps, cas['nclosed']),
                iteration_speedup=float(re.search(r' total=([\d.]+)s', ref['profile'])[1])/stats['profile_s']['total'])
        out['runs'][folder.name] = stats
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='mode', required=True)
    create = subs.add_parser('input')
    create.add_argument('--cumulative', action='store_true')
    report = subs.add_parser('compare')
    report.add_argument('abcd', type=Path)
    report.add_argument('hcore', type=Path)
    report.add_argument('run', type=Path, nargs='+')
    args = parser.parse_args()
    obj = inputs(args.cumulative) if args.mode == 'input' else analyze(args.abcd, args.hcore, args.run)
    print(json.dumps(obj, indent=2, allow_nan=False), end='' if args.mode == 'input' else '\n')
