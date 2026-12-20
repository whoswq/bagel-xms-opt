#!/usr/bin/env python3
"""Compare optimized SA2/SA3 wavefunctions, preserving spin and determinant phases."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys

import numpy as np

CAS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CAS/'abcd'), str(CAS/'stability')]
from overlap import Snapshot, occupations, array, spin_overlaps, inner
from symmetry import representation


class Frames:
    def __init__(self, path, metric):
        self.folder = path
        self.root = np.linalg.cholesky(metric).T
        args = json.loads((path/'input.json').read_text())['bagel']
        mol, cas = args[0], args[-1]
        expected = json.loads((CAS/'energy_suite.json').read_text())['ta']['input'][0]
        for field in ('geometry','basis','df_basis'):
            if mol[field] != expected[field]:
                raise ValueError('Changed molecule or basis')
        self.c, self.a, self.states = [cas[k] for k in ('nclosed','nact','nstate')]
        sd = path/'snapshots'
        self.bits = [occupations(sd/f,self.a) for f in ('alpha.txt','beta.txt')]
        if any(self.c+b.shape[1] != 88 for b in self.bits):
            raise ValueError('Unexpected spin or electron count')
        self.cas = cas

    def read(self, closed, op=None, k='final'):
        # Promote any extra doubly occupied columns to the front of each
        # active string, preserving the relative signs of all determinants.
        extra = self.c-closed
        if extra < 0:
            raise ValueError('Cannot increase the common core')
        bits = tuple(np.column_stack((np.tile(np.arange(extra),(len(t),1)), t+extra)) for t in self.bits)
        folder = self.folder/'snapshots'
        mo = array(folder/f'{k}.mo',(778,self.c+self.a))
        ci = array(folder/f'{k}.ci',(self.states,*map(len,self.bits)),order='C')
        return Snapshot(self.root @ (mo if op is None else op@mo),ci,bits).normalized(closed)


class Run(Frames):
    def __init__(self, path, metric):
        super().__init__(path,metric)
        cas = self.cas
        log = (path/'run.log').read_text()
        if ('Second-order optimization converged.' not in log or 'EXCEPTION RAISED' in log or
                'ABCD_FINAL ' not in log or (path/'exit.txt').read_text().strip()!='0'):
            raise ValueError(f'Incomplete solver run in {path}')
        marker, = re.findall(r'CAS_FINAL ([^\n]+)', log)
        n, rms, *values = marker.split()
        self.energy = np.array(list(map(float,values)))
        if (len(values)!=self.states or not 0 <= float(rms) < cas['thresh'] or
                not np.all(np.isfinite(self.energy))):
            raise ValueError('Incomplete or unconverged state list')
        self.steps = [int(i) for i in re.findall(r'ABCD_MACRO iter=(\d+)', log)]
        if self.steps != list(range(int(n)+1)):
            raise ValueError('Incomplete macro log')
        wall, rss = (path/'run.time').read_text().split()
        self.report = dict(closed=self.c, active=self.a, states=self.states,
                           active_indices=cas['active'], macro=len(self.steps), micro=log.count('ABCD_MICRO '),
                           rms=float(rms), energy_Eh=self.energy.tolist(), gaps_Eh=np.diff(self.energy).tolist(),
                           average_Eh=float(np.mean(self.energy)), wall_s=float(wall), peak_host_kiB=int(rss),
                           method_s={k:float(v) for k,v in re.findall(r'\* METHOD: (\w+)\s+([\d.]+)',log)},
                           rejected=list(map(int,re.findall(r'ABCD_REJECT iter=(\d+)',log))),
                           profile=re.findall(r'\[CASOPT_PROF\] ([^\n]+)',log)[0],
                           sha256={f:hashlib.sha256((path/f).read_bytes()).hexdigest() for f in
                                   ('input.json','initial.bin','run.log','snapshots/final.mo','snapshots/final.ci')})
        self.report['phases_s'] = {k:float(v) for k,v in re.findall(
            r'(\w+)=([0-9.]+)s\b',self.report['profile'])}
        for key in ('CUDA_CAS_ADAPTIVE','CUDA_CI_PRECISION','CUDA_CI'):
            rows = re.findall(r'^\s*'+key+r' (.+)$',log,re.M)
            if rows:
                self.report[key] = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)(?=\s|$)',rows[-1])}
        cpu_digest = re.findall(r'ABCD_WHITE sha256=(\w+)',log)
        self.report['backend'] = 'CPU' if cpu_digest else 'GPU'
        if cpu_digest:
            if len(cpu_digest)!=1 or 'CUDA_CI' in self.report:
                raise ValueError('Unexpected CPU backend')
            self.report['L_sha256'] = cpu_digest[0]
        if ({'micro','denom','total'} - set(self.report['phases_s']) or
                (not cpu_digest and self.report['CUDA_CI']['states']!=self.states)):
            raise ValueError('Incomplete timing or CI metadata')
        if self.states == 3:
            gaps = [float(x) for x in re.findall(r'ABCD_MACRO .*?gap21=(\S+)',log)]
            if len(gaps)!=len(self.steps) or not np.all(np.isfinite(gaps)):
                raise ValueError('Missing excited-state gaps')
            self.accepted = [i for i in self.steps if i not in self.report['rejected']]
            self.near = min(self.accepted,key=lambda i:abs(gaps[i]))
            self.report.update(closest_step=self.near, gap21_at_closest_Eh=gaps[self.near],
                               accepted=self.accepted,gap21_Eh=[gaps[i] for i in self.accepted])
        rhf = re.findall(r'RHF_RESULT energy=(\S+)',log)
        if rhf:
            self.report['rhf_Eh'] = float(rhf[0])
            if ('reuse_whitened=1 raw_host_bytes=0' not in log or
                    'CUDA_CAS_SPECTRAL representation=whitened metric=identity moduli=20' not in log):
                raise ValueError('Unexpected spectral handoff')


def characterize(left, right, c):
    a, b = spin_overlaps(left.mo.T@right.mo,c,left.strings,right.strings)
    projected = a@right.ci@b.T
    cross = np.einsum('iab,jab->ij',left.ci,projected)
    proj_left = a.T@left.ci@b
    sv = np.linalg.svd(cross,compute_uv=False)
    if (not np.all(np.isfinite(sv))) or sv[0]>1.+1.e-7:
        raise ValueError('Invalid normalized cross overlap')
    out = dict(abs_overlap=np.abs(cross).tolist(), singular=sv.tolist(),
               left_in_right_CAS=np.sum(proj_left**2,axis=(1,2)).tolist(),
               right_in_left_CAS=np.sum(projected**2,axis=(1,2)).tolist())
    if min(cross.shape)==3:
        out['S12_singular'] = np.linalg.svd(cross[1:,1:],compute_uv=False).tolist()
    return out


def pair(left,right,ops):
    c = min(left.c,right.c)
    a = left.read(c)
    all_ops = {name:characterize(a,right.read(c,op),c) for name,op in ops.items()}
    def best(field):
        return max(all_ops,key=lambda k:np.sum(np.square(all_ops[k][field])))
    result = dict(best_total=best('singular'),all=all_ops)
    if min(left.states,right.states)==3:
        result['best_S12'] = best('S12_singular')
    return result


def characters(run, ops):
    """D2 diagonal projectors in the order I, C2x, C2y, C2z."""
    c = run.c
    x = run.read(c)
    keys = ['I','C2x','C2y','C2z']
    labels = ['+++','+--','-+-','--+']
    block = np.array([inner(x,run.read(c,ops[key]),c) for key in keys])
    table = np.array([[1]+[1 if s=='+' else -1 for s in label] for label in labels])
    weights = table @ np.diagonal(block,axis1=1,axis2=2) / 4.
    if np.min(weights)<-1.e-8 or np.max(np.abs(np.sum(weights,axis=0)-1.))>1.e-8:
        raise ValueError('Invalid D2 projector')
    return dict(weights=dict(zip(labels,weights.tolist())),representations=dict(zip(keys,block.tolist())))


def track(run):
    """Follow each accepted pair in the original frame, with no D2 alignment."""
    near, trace, swaps = {}, [], []
    start = run.accepted.index(run.near)
    prev = run.read(run.c, k=run.accepted[0])
    for pos, (i,j) in enumerate(zip(run.accepted,run.accepted[1:])):
        point = run.read(run.c,k=j)
        v = characterize(prev,point,run.c)
        if start-2 <= pos < start+2:
            near[f'{i}-{j}'] = v
        a = np.array(v['abs_overlap'])[1:,1:]
        if np.linalg.norm(np.diag(a[:,::-1])) > np.linalg.norm(np.diag(a)):
            swaps.append(j)
        trace.append(dict(S12_abs=a.tolist(),S12_singular=v['S12_singular']))
        prev = point
    run.report.update(swaps=swaps, steps_S12=trace)
    return near


def differences(left, right):
    """Report signed differences and test each state and independent gap."""
    values = {f'E{i}': (float(x), float(y)) for i,(x,y) in enumerate(zip(left.energy,right.energy))}
    for i,j in itertools.combinations(range(left.states),2):
        values[f'gap{j}{i}'] = tuple(float(r.energy[j]-r.energy[i]) for r in (left,right))
    tests = {k:x-y for k,(x,y) in values.items()}
    # Preserve the final energy criterion and also report the operator tolerance.
    relative = {k:1.e-12*max(abs(x),abs(y)) for k,(x,y) in values.items()}
    failed = [k for k,d in tests.items() if abs(d)>max(relative[k],1.e-12)]
    fallback = [k for k,d in tests.items() if relative[k]<abs(d)<=1.e-12]
    return dict(delta_Eh=tests, mean_Eh=float((left.energy-right.energy).mean()), tolerance_Eh=1.e-10,
                failed=sum(abs(x)>1.e-10 for x in tests.values()), abs_fallback=0,
                mixed_1e_minus_12=dict(failed=len(failed),abs_fallback=len(fallback),
                                failed_keys=failed,abs_fallback_keys=fallback))


def early(left,right):
    """Follow matched early SA3 steps before trajectories cease to coincide."""
    def records(run):
        import collections
        log = (run.folder/'run.log').read_text()
        counts = collections.Counter(map(int,re.findall(r'ABCD_MICRO iter=(\d+)',log)))
        updates = {int(i):dict(norm=float(d),trust=int(t),scale=float(lam),micro=counts[int(i)])
                   for i,d,t,lam in re.findall(
                       r'ABCD_UPDATE iter=(\d+).*?norm=(\S+).*?tr=(\d) lambda=(\S+)',log)}
        energy = {int(i):np.array([float(a),float(b),float(c)]) for i,a,b,c in re.findall(
            r'ABCD_MACRO iter=(\d+).*?energy0=(\S+) energy1=(\S+) energy2=(\S+)',log)}
        return updates,energy
    a,ea = records(left)
    b,eb = records(right)
    rows = []
    for i in sorted(set(ea)&set(eb)):
        if i in left.report['rejected'] or i in right.report['rejected']:
            break
        ov = characterize(left.read(left.c,k=i),right.read(right.c,k=i),left.c)
        rows.append(dict(macro=i,delta_Eh=(ea[i]-eb[i]).tolist(),
                         left_update=a.get(i),right_update=b.get(i),
                         abs_overlap=ov['abs_overlap'],S12_singular=ov['S12_singular']))
        if ov['S12_singular'][-1]<0.90:
            break
    return rows


def at_limit(folder):
    """Keep a capped sensitivity run out of converged energy and overlap tables."""
    log = (folder/'run.log').read_text()
    cas = json.loads((folder/'input.json').read_text())['bagel'][-1]
    if ('Max iteration reached during the second-order optimization' not in log or
            'CAS_FINAL ' in log or 'ABCD_FINAL ' in log):
        raise ValueError('Unexpected failure, inspect the run log')
    steps = [(int(i),float(v)) for i,v in re.findall(r'ABCD_GRAD iter=(\d+) rms=(\S+)',log)]
    if not steps or steps[-1][0]!=cas['maxiter']-1:
        raise ValueError('Missing last gradient')
    end = re.findall(r'ABCD_MACRO .*?energy0=(\S+) energy1=(\S+) energy2=(\S+)',log)[-1]
    wall, rss = (folder/'run.time').read_text().strip().splitlines()[-1].split()
    run = Frames(folder,array(folder/'snapshots/overlap.bin',(778,778)))
    gaps = [float(v) for v in re.findall(r'ABCD_MACRO .*?gap21=(\S+)',log)]
    rejected = set(map(int,re.findall(r'ABCD_REJECT iter=(\d+)',log)))
    run.accepted = [i for i in range(len(gaps)) if i not in rejected]
    run.near = min(run.accepted,key=lambda i:gaps[i])
    run.report = dict(accepted=run.accepted,gap21_Eh=[gaps[i] for i in run.accepted],
                      closest_step=run.near, gap21_at_closest_Eh=gaps[run.near])
    track(run)
    return dict(**run.report,converged=False,reason='maxiter',active_indices=cas['active'],threshold=cas['thresh'],
                macro=cas['maxiter'],micro=log.count('ABCD_MICRO '),wall_s=float(wall),peak_host_kiB=int(rss),
                min_gradient=min(steps,key=lambda p:p[1]),last_gradient=steps[-1],
                last_macro_Eh=list(map(float,end)),sha256={
                    f:hashlib.sha256((folder/f).read_bytes()).hexdigest()
                    for f in ('run.log','initial.bin','input.json')})


def report(dirs,h):
    ref = dirs['SA2-8']
    s = array(ref/'snapshots/overlap.bin',(778,778)) if (ref/'snapshots/overlap.bin').exists() else array(
        dirs['SA3-8']/'snapshots/overlap.bin',(778,778))
    g = json.loads((ref/'input.json').read_text())['bagel'][0]['geometry']
    ops, _ = representation(g,s,array(h,s.shape))
    runs = {k:Run(path,s) for k,path in dirs.items()}
    for label in ('C','D'):
        keys = ('two-'+label, 'rhf-'+label)
        if all(k in runs for k in keys):
            two, three = [json.loads((dirs[k]/'input.json').read_text()) for k in keys]
            if tuple(runs[k].states for k in keys) != (2,3):
                raise ValueError('Expected a paired SA2/SA3 control')
            two['bagel'][-1]['nstate'] = 3
            if two != three:
                raise ValueError(f'More than nstate changed for RHF {label}')
    tensors = {r.cas.get('common_df') for r in runs.values()
               if r.report['backend']=='GPU' and 'rhf_Eh' not in r.report}
    if len(tensors)>1 or None in tensors:
        raise ValueError('GPU restarts must use a common DF file')
    # Independent atomic-start trajectories must share the full RHF solution.
    for k, r in runs.items():
        if 'rhf_Eh' not in r.report:
            if r.report['backend']=='CPU':
                ref_run = json.loads((CAS/'abcd/results.json').read_text())['runs']['cpu-D']
                if (r.report['L_sha256'] != ref_run['l_digest'] or
                    r.report['sha256']['initial.bin']!=ref_run['reordered_digest']):
                    raise ValueError('Changed CPU D orbitals or compensated DF tensor')
                r.report['seed_rhf_Eh'] = ref_run['rhf_energy']
                continue
            if not np.array_equal(array(r.folder/'seed.bin',(778,778)),array(r.folder/'initial.bin',(778,778))):
                raise ValueError('Changed SA2 seed orbitals')
            if k.startswith(('rhf-','two-')):
                ref_run = json.loads((CAS/'abcd/results.json').read_text())['runs']['cpu-'+k[-1]]
                if r.report['sha256']['initial.bin'] != ref_run['reordered_digest']:
                    raise ValueError('Wrong CPU RHF initial orbitals')
                r.report['seed_rhf_Eh'] = ref_run['rhf_energy']
            continue
        start = array(r.folder/'initial.bin',(778,778))
        if k=='SA2-8':
            original = set(map(bytes,start.T.copy()))
        if set(map(bytes,start.T.copy())) != original:
            raise ValueError(f'Changed RHF orbitals in {k}')
    out = dict(runs={k:r.report for k,r in runs.items()},pairs={},near={})
    for key,r in runs.items():
        r.report['D2'] = characters(r,ops)
        if r.states == 3:
            out['near'][key] = track(r)
    for i,j in itertools.combinations(runs,2):
        out['pairs'][f'{i}/{j}'] = pair(runs[i],runs[j],ops)
    out['contrasts'] = {i+'/'+j:differences(runs[i],runs[j]) for i,j in [
        ('rhf-D','cpu-high-3'),('SA3-8','cpu-high-3'),('rhf-C','rhf-D'),
        ('SA3-8','rhf-D'),('two-C','two-D')] if i in runs and j in runs}
    out['early'] = {tag:early(*(runs[k] for k in tag.split('/'))) for tag in out['contrasts']
                    if runs[tag.split('/')[0]].states==3}
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='Parent of sa3-1220 and fast-spectral-1220')
    p.add_argument('hcore',type=Path)
    p.add_argument('--partial',action='store_true')
    args = p.parse_args()
    base = args.root/'sa3-1220'
    paths = {'SA2-8':args.root/'fast-spectral-1220/resume20','SA3-8':base/'gpu/full',
             'SA2-10':base/'gpu/sa2expanded','SA3-10':base/'gpu/expanded','alt-10':base/'gpu/alt',
             'from-C':base/'seeds/C','from-D':base/'seeds/D',
             'rhf-C':base/'seeds/rhf-C','rhf-D':base/'seeds/rhf-D',
             'cpu-high-3':base/'cpu/D','continued':base/'seeds/continued',
             'two-C':base/'seeds/two-C','two-D':base/'seeds/two-D'}
    if args.partial:
        paths = {k:v for k,v in paths.items() if (v/'exit.txt').is_file()}
    limited = {}
    if 'alt-10' in paths and (paths['alt-10']/'exit.txt').read_text().strip()=='0':
        paths.pop('continued',None)
    if 'alt-10' in paths and (paths['alt-10']/'exit.txt').read_text().strip()!='0':
        limited['alt-10'] = at_limit(paths.pop('alt-10'))
    result = report(paths,args.hcore)
    result['limited'] = limited
    if 'continued' in paths:
        src = base/'gpu/alt/snapshots'/f"{limited['alt-10']['macro']-1}.mo"
        if not (paths['continued']/'initial.bin').read_bytes().startswith(src.read_bytes()):
            raise ValueError('Continued MO differs from the last evaluated frame')
        buf = (paths['continued']/'run.log').read_text()
        first, = re.findall(r'ABCD_MACRO iter=0 (.+)',buf)
        initial = np.array([float(v) for v in re.findall(r'energy[012]=(\S+)',first)])
        result['runs']['continued']['replay_delta_Eh'] = (initial-limited['alt-10']['last_macro_Eh']).tolist()
    print(json.dumps(result,indent=2,allow_nan=False))
