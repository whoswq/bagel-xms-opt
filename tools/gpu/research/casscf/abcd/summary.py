"""Report the ABCD queue, independent-trajectory diagnostics and final energy acceptance."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import time

FIELDS = ('E0', 'E1', 'gap')
TOL = 1.e-10


def energies(e0, e1):
    a, b = float(e0), float(e1)
    gap = b-a
    if not all(map(math.isfinite, (a, b, gap))):
        raise ValueError('nonfinite energy')
    return dict(E0=a, E1=b, gap=gap)


def difference(a, b):
    return {key: b[key]-a[key] for key in FIELDS}


def progress(folder):
    state = folder/'status.json'
    if not state.is_file():
        return dict(status='pending')
    run = json.loads(state.read_text())
    data = {key: run[key] for key in ('status','pid','started','cpus','rhf_mode','spectral',
            'rhf_sha256','rhf_energy','rhf_residual','csf_sha256','binary_sha256','ended',
            'wall_s','error','macro','micro') if key in run}
    log = (folder/'run.log').read_text(errors='replace')
    for key, pattern in (
            ('initial_digest', r'ABCD_MO sha256=(\w+)'),
            ('j_digest', r'J_sha256=(\w+)'), ('b_digest', r'B_sha256=(\w+)'),
            ('l_digest', r'ABCD_WHITE sha256=(\w+)'),
            ('method', r'ABCD_METRIC .* method=(\S+)'),
            ('df_rank', r'ABCD_METRIC .* rank=(\d+)'),
            ('correction', r'ABCD_CORRECTION (.+)'),
            ('optimizer', r'CASOPT enabled: (.+)'),
            ('profile', r'\[CASOPT_PROF\] (.+)')):
        # Hashes and ranks can occur before another field on the same line.
        # Ignore an incomplete last line while the job is still writing it.
        match = re.search(pattern+r'(?=(?:[ \t][^\n]*)?\n)', log)
        if match:
            data[key] = match[1]
    if run.get('initial_sha256'):
        data['reordered_digest'] = run['initial_sha256']
    steps = {}
    for i, r, a, b in re.findall(
            r'ABCD_MACRO iter=(\d+) radius=(\S+) energy0=(\S+) energy1=(\S+) gap=\S+\n', log):
        steps[int(i)] = dict(**energies(a,b), radius=float(r), micro=0, rejected=False,
                             first_nonunit_lambda=None, update=None)
    for i in re.findall(r'ABCD_REJECT iter=(\d+) .+\n', log):
        steps[int(i)]['rejected'] = True
    for i, grad, ci in re.findall(r'ABCD_GRAD iter=(\d+) rms=(\S+) ci=(\S+) .+\n', log):
        steps[int(i)].update(orbital_rms=float(grad), ci_rms=float(ci))
    for i, attempt, micro, value in re.findall(
            r'ABCD_MICRO iter=(\d+) pass=(\d+) micro=(\d+) [^\n]+? lambda=(\S+) .+\n', log):
        entry = steps[int(i)]
        entry['micro'] += 1
        if float(value)!=1. and entry['first_nonunit_lambda'] is None:
            entry['first_nonunit_lambda'] = {'pass': int(attempt), 'micro': int(micro), 'lambda': float(value)}
    for i, radius, norm, peak, tr, value in re.findall(
            r'ABCD_UPDATE iter=(\d+) radius=(\S+) norm=(\S+) max=(\S+) tr=(\S+) lambda=(\S+)\n', log):
        steps[int(i)]['update'] = {'radius': float(radius), 'norm': float(norm), 'max': float(peak),
                                   'tr': tr in ('1','true'), 'lambda': float(value)}
    data.update(steps=steps, rejected=sum(s['rejected'] for s in steps.values()))
    if data['status'] != 'done':
        return data
    for field, recorded in (('initial_digest', 'rhf_sha256'), ('j_digest', 'j_sha256'),
                            ('b_digest', 'b_sha256'), ('df_rank', 'rank')):
        if data.get(field) != str(run[recorded]):
            raise ValueError('Missing or inconsistent '+field)
    # The production CASSCF driver returns energy_ at orbital convergence.
    # The post-canonicalization CI audit solves a slightly rotated problem.
    (i, grad, a, b), = re.findall(r'CAS_FINAL (\d+) (\S+) (\S+) (\S+)', log)
    (x, y), = re.findall(r'ABCD_FINAL .* energy0=(\S+) energy1=(\S+) gap=', log)
    final = energies(a,b)
    post = energies(x,y)
    if not 0 <= float(grad) < json.loads((folder/'input.json').read_text())['bagel'][-1]['thresh']:
        raise ValueError('orbital convergence not established')
    if ('Second-order optimization converged.' not in log or 'EXCEPTION RAISED' in log
            or int(i) != max(steps) or run['macro'] != len(steps)):
        raise ValueError('incomplete CASSCF log')
    if run.get('side')=='gpu' and ('CUDA_CI_PLAN' not in log or 'CUDA_CAS_LEASE' not in log):
        raise ValueError('missing CUDA CI or DF evidence')
    data.update(final=final, converged_at=int(i), orbital_rms=float(grad), after_semi=post,
                semi_delta=difference(final,post))
    return data


def trajectory(left, right):
    common = sorted(set(left['steps']) & set(right['steps']))
    # Only compare intermediate macro evaluations. Rejected trials are
    # retained with flags so a branch change can be distinguished from drift.
    common = [i for i in common if i != left.get('converged_at') and i != right.get('converged_at')]
    report = dict(common=len(common), different_acceptance=[
        i for i in common if left['steps'][i]['rejected'] != right['steps'][i]['rejected']])
    for key in FIELDS:
        errors, warnings = {}, []
        for i in common:
            a, b = left['steps'][i][key], right['steps'][i][key]
            errors[i] = abs(b-a)
            if errors[i] > max(TOL*max(abs(a),abs(b)), 1.e-12):
                warnings.append(i)
        report[key] = dict(max_abs=max(errors.values(),default=None),
                           worst_step=max(errors,key=errors.get) if errors else None,
                           warning_count=len(warnings), warnings=warnings)
    return report


def pair(a,b):
    state = (a['status'], b['status'])
    out = dict(status='failed' if 'failed' in state else 'pending', abs_fallback=0)
    if a.get('steps') and b.get('steps'):
        out['intermediate'] = trajectory(a,b)
    if state == ('done','done'):
        delta = difference(a['final'],b['final'])
        out['delta_gpu_minus_cpu'] = delta
        out['failed'] = {k: int(abs(delta[k])>TOL) for k in FIELDS}
        out['status'] = 'failed' if any(out['failed'].values()) else 'passed'
    elif out['status']=='failed':
        out['failed'] = {k: 1 for k in FIELDS}
    return out


def report(root):
    data, issues = {}, []
    for side in ('cpu','gpu'):
        for letter in 'ABCD':
            tag = side+'-'+letter
            try:
                data[tag] = progress(root/side/letter)
            except (OSError,ValueError,KeyError) as exc:
                data[tag] = dict(status='failed', error=repr(exc))
    def same(key, tags):
        if len({data[t][key] for t in tags if key in data[t]}) > 1:
            issues.append(key+' differs in '+', '.join(tags))
    for key in ('binary_sha256','csf_sha256','optimizer','j_digest','b_digest','df_rank'):
        same(key, data)
    for side in ('cpu','gpu'):
        for letters in ('AC','BD'):
            for key in ('rhf_sha256','initial_digest','reordered_digest'):
                same(key, [side+'-'+l for l in letters])
        for letters in ('AB','CD'):
            for key in ('method','l_digest'):
                same(key, [side+'-'+l for l in letters])
    pairs = {k:pair(data['cpu-'+k],data['gpu-'+k]) for k in 'ABCD'}
    contrasts = {}
    for side in ('cpu-', 'gpu-'):
        for x,y in ('AB','CD','AC','BD'):
            a,b = data[side+x], data[side+y]
            if a.get('final') and b.get('final'):
                contrasts[side+y+'-'+x] = difference(a['final'],b['final'])
    old = root/'rhf/cpu-fp64.log'
    calibration = {}
    if old.exists():
        steps = data['cpu-A'].get('steps',{})
        for i, a, b in re.findall(r'STEP_RESULT (\d+) (\S+) (\S+)',old.read_text()):
            if int(i) in steps:
                calibration[int(i)] = difference(energies(a,b), steps[int(i)])
    complete = all(run['status']=='done' for run in data.values())
    return dict(as_of=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                runs=data, cpu_A_minus_original=calibration, pairs=pairs, contrasts=contrasts,
                complete=complete, integrity_issues=issues,
                acceptance='invalid' if issues else 'failed' if any(x['status']=='failed' for x in pairs.values())
                           else 'passed' if complete else 'pending')


def show(results):
    print(results['as_of'], results['acceptance'])
    for tag,v in results['runs'].items():
        steps = v.get('steps',{})
        print(tag, v['status'], 'macros',len(steps), 'rejected',v.get('rejected',0), end=' ')
        pos = v.get('final') or (steps[max(steps)] if steps else {})
        if pos:
            print(*(f'{k}={pos[k]:.14f}' for k in FIELDS), end=' ')
        print(v.get('error',''))
    for key,item in results['pairs'].items():
        if 'failed' in item:
            print(key,item['status'],item.get('delta_gpu_minus_cpu',''), 'failed', item['failed'])
    for issue in results['integrity_issues']:
        print('INVALID', issue)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path,nargs='?',default=Path.cwd())
    ap.add_argument('--json',type=Path,help='Atomically save the complete report')
    ap.add_argument('--watch',type=int,metavar='SECONDS',help='Update until all complete or a case fails')
    args = ap.parse_args()
    while True:
        result = report(args.directory)
        if args.json:
            tmp = args.json.with_name(args.json.name+'.tmp.'+str(os.getpid()))
            tmp.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
            tmp.replace(args.json)
        show(result)
        if (not args.watch or result['complete']
                or any(x['status']=='failed' for x in result['runs'].values())):
            break
        time.sleep(args.watch)
