"""Collect compact GPU evidence and recheck each accepted or rejected CI solve."""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
from statistics import median

from audit_schedule import checked, field
from summary import run, compare, read_samples, unpack
from traffic import traffic

base = Path(__file__).resolve().parent/'results'


def save_logs(dst, entries, filename='macros.txt'):
    """Merge logs without altering their bytes, and check the round trip."""
    records = {name:path.read_bytes() for name,path in entries}
    text = b''.join(b'@@ '+name.encode()+b'\n'+body for name,body in records.items())
    path = dst/filename
    path.write_bytes(text)
    if {k:v.body.encode() for k,v in unpack(path.read_text()).items()}!=records:
        raise ValueError('Log did not round-trip')


def collect(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    keep = ('GUGA_', 'resident_complete ', 'RHF_RESULT ', 'ACTIVE_GUESS ', 'CUDA_CAS_DEVICE ', 'CUDA_CASSCF ',
            '* CASOPT ', '* Second-order optimization ', '* METHOD:', 'res : ',
            'pool_bytes=', 'limit_bytes=', 'exit_code=', '[CASOPT_PROF] ',
            'CUDA_CAS_HESSIAN ', 'CUDA_CAS_SCHEDULE ', 'CUDA_CAS_ERI ', 'CUDA_CAS_GEMM ')
    lines = [line.strip() for line in (src/'job.log').read_text().splitlines()
             if line.strip().startswith(keep)]
    if any('/home/' in line or '/scratch/' in line for line in lines):
        raise ValueError('Check private paths before exporting logs')
    (dst/'job.txt').write_text('\n'.join(lines)+'\n')
    shutil.copyfile(src/'full.json', dst/'input.json')
    entries = []
    for line in lines:
        if not line.startswith('GUGA_WORK '):
            continue
        key = 'macro-'+str(field(line,'iter',int))
        for name in ('ci','rdm','transport'):
            if key!='macro-0' or name!='transport':
                entries.append((key+'-'+name+'.txt',src/key/(name+'.log')))
    save_logs(dst,entries)


def inspect(path, tol=1.e-10):
    data = run(path)
    log = path.read_text()
    defects = [float(s) for s in re.findall(r'fp64_rms=(\S+)',log)]
    shifts = [abs(float(s)) for s in re.findall(r'rayleigh_shift=(\S+)',log)]
    batches = re.findall(r'count=(\d+) sigma_s=(\S+) .*fp64_audit=(\d) trial_fp32=(\d)',log)
    if (not data['converged'] or data['fallback'] or not 0<=data['rms']<tol or
        len(defects)!=5 or any(not 0<=x<tol for x in defects) or
        len(shifts)!=5 or any(not x<1.e-11 for x in shifts) or
        sum(int(n) for n,_,audit,trial in batches if (audit,trial)==('1','0'))<5 or
        field(log,'target_rms')!=tol or data['iterations']>100):
        raise ValueError(f'Invalid CI audit in {path}')
    fast = [(int(n),float(t)) for n,t,_,trial in batches if trial=='1']
    data.update(max_shift_Eh=max(shifts),trial_vectors=sum(n for n,t in fast),
                refinements=log.count('refine iteration='))
    if any(n==5 for n,t in fast):
        data['median_trial5_s']=median(t for n,t in fast if n==5)
    return data


def benchmark(logs, label, reference):
    original_path = (read_samples(base/'schedule') if reference.startswith('auto') else logs)[reference+'.txt']
    late = reference=='tail0'
    original = inspect(original_path,5.e-12) if late else run(original_path)
    current = inspect(logs[label+'.txt'],5.e-12 if late else 1.e-10)
    result = compare(original,current)
    log = logs[label+'-overlap.txt'].read_text()
    rows = [[float(s) for s in row.split('weight=')[0].split()]
            for row in log.splitlines() if 'weight=' in row]
    if (len(rows)!=5 or any(len(row)!=5 or not math.isclose(abs(row[i]),1.,abs_tol=1.e-8)
                            for i,row in enumerate(rows)) or result['failed'] or
        checked(logs[label+'-rdm.txt'])!=30 or current['scope_peak_bytes']>current['limit_bytes'] or
        'exit_code=0 ' not in log or not original['converged']):
        raise ValueError(f'Mismatched fixed input {label}')
    return dict(validation=result,run=current,retained=field(log,'mean_retained'),
                baseline_s=original['wall_s'],speedup=round(original['wall_s']/current['wall_s'],4),
                saved_pct=round(100*(1-current['wall_s']/original['wall_s']),3))


def independent(dst, logs, i):
    name = 'cold'+str(i)
    previous = run(macro_logs(dst)[f'macro-{i}-ci.txt'])
    current = inspect(logs[name+'.txt'],5.e-12)
    log = logs[name+'-overlap.txt'].read_text()
    rows = [[float(s) for s in row.split('weight=')[0].split()]
            for row in log.splitlines() if 'weight=' in row]
    if len(rows)!=5 or any(len(row)!=5 for row in rows) or 'exit_code=0 ' not in log:
        raise ValueError('Invalid cross-check of independent roots')
    result = compare(previous,current)
    result.update(rdm_checks=checked(logs[name+'-rdm.txt']),retained=field(log,'mean_retained'),
                  min_diagonal=min(abs(row[j]) for j,row in enumerate(rows)),run=current)
    return result


def macro_logs(dst):
    packed = dst/'macros.txt'
    if packed.exists():
        return unpack(packed.read_text())
    return {p.name:p for p in dst.glob('macro-*.txt')}


def trajectory(dst):
    logs = macro_logs(dst)
    text = (dst/'job.txt').read_text()
    spec = json.loads((dst/'input.json').read_text())['bagel']
    cas = spec[-1]
    opt = cas['casscf_opt']
    if (cas['nact']!=16 or cas['nstate']!=5 or cas['nclosed']!=62 or cas['nspin'] or
        cas['ci_basis']!='csf' or cas['thresh']!=1.e-10 or cas['thresh_fci']!=1.e-10 or
        opt['orbital_extrapolation'] or opt['adaptive_fci_thresh'] or not spec[0]['gpu']['enabled']):
        raise ValueError('Unexpected physical input or thresholds')
    lines = text.splitlines()
    output = []
    last = -1
    pending = None
    for line in lines:
        if line.startswith('GUGA_BEGIN '):
            i = field(line,'iter',int)
            tol = field(line,'tol')
            if i!=len(output) or pending or field(line,'parent',int)!=last or not 0<tol<=cas['thresh_fci']:
                raise ValueError('Broken CI checkpoint chain')
            if last>=0 and output[last]['grad']<1.e-5 and tol>5.e-12:
                raise ValueError('Missing endgame tightening')
            pending = dict(iter=i, parent=last, tol=tol, micro=0)
        elif line.startswith('GUGA_WORK '):
            key = 'macro-'+str(i)
            source = logs[key+'-ci.txt']
            ci = inspect(source,tol)
            if 'tail_saved_h2d=' in source.read_text():
                old,new = traffic(source)
                ci.update(saved_h2d=old-new)
            rdm = logs[key+'-rdm.txt']
            if (field(line,'iter',int)!=i or checked(rdm)!=30 or
                ci['rms']!=field(line,'rms') or ci['iterations']!=field(line,'iterations',int)):
                raise ValueError(f'Failed orbital handoff {i}')
            pending.update(ci=ci,worker_s=field(line,'worker_s'),rdm_error=field(rdm.read_text(),'worst_relative'))
            if last>=0:
                log = logs[key+'-transport.txt'].read_text()
                pending.update(retained=field(log,'mean_retained'))
        elif line.startswith(('GUGA_MACRO ','GUGA_REJECT ')):
            rejected = line.startswith('GUGA_REJECT ')
            e = field(line,'energy')
            if (field(line,'iter',int)!=i or not abs(pending['ci']['mean_Eh']-e)<1.e-11):
                raise ValueError('Mismatched state average')
            pending.update(rejected=rejected,mean_Eh=e)
            if not rejected:
                last=i
                pending.update(grad=field(line,'grad'),radius=field(line,'tr'),seconds=field(line,'seconds'))
            output.append(pending)
            pending=None
        elif line.startswith('res : '):
            output[-1]['micro']+=1
        elif line.startswith('GUGA_UPDATE '):
            output[-1].update(step_norm=field(line,'norm'),seconds=field(line,'seconds'))
    final = [line for line in lines if line.startswith('GUGA_CONVERGED ')]
    rhf = next(line for line in lines if line.startswith('RHF_RESULT '))
    passed = bool(field(rhf,'residual')<spec[1]['thresh'] and
                  len(final)==1 and not pending and last==len(output)-1 and last>=0 and
                  field(final[0],'iter',int)==last and abs(field(final[0],'energy')-output[-1]['mean_Eh'])<1e-11 and
                  output[-1]['grad']<cas['thresh'] and '* Second-order optimization converged' in text and
                  'exit_code=0 ' in text and field(text,'scope_peak_bytes',int)<=field(text,'limit_bytes',int))
    result = dict(converged=passed,rhf_Eh=field(rhf,'energy'),solves=len(output),rejected=sum(m['rejected'] for m in output),
                  pending=pending,rdm_checks=30*len(output),micro=sum(m['micro'] for m in output),
                  steps=output)
    if output:
        result['device_sample_GiB']=max(m['ci']['device_used_sample_GiB'] for m in output)
        for key in ('ci_s','sigma_s','density_s','iterations','vectors','trial_vectors'):
            result[key]=round(sum(m['ci'][key] for m in output),6)
    if passed:
        if (field(text,'macros',int)!=len(output) or field(text,'micros',int)!=result['micro'] or
            field(text,'fallbacks',int)!=0):
            raise ValueError('Inconsistent GPU orbital profile')
        if 'tail_saved_h2d=' in logs['macro-0-ci.txt'].read_text():
            result['saved_h2d']=sum(m['ci']['saved_h2d'] for m in output)
        if 'reused_graph=1' in logs[f'macro-{last}-ci.txt'].read_text():
            if 'resident_complete ' not in text or field(text,'final',int)!=last:
                raise ValueError('Missing resident worker shutdown')
            result['checkpoints']=field(text,'checkpoints',int)
            for m in output[1:]:
                record=logs[f"macro-{m['iter']}-ci.txt"].read_text()
                if field(record,'reused_graph',int)!=1 or field(record,'resident_restart',int)!=int(m['iter']==1+m['parent']):
                    raise ValueError('Invalid cached guess or graph reuse')
        energies=output[-1]['ci']['energies_Eh']
        result.update(casscf_s=field(final[0],'seconds'),wall_s=field(text,'wall_s'),
                      scope_peak_bytes=field(text,'scope_peak_bytes',int),
                      gaps_Eh=[energies[j]-energies[i] for i in range(5) for j in range(i+1,5)])
    return result


def paired(reference, dst, now):
    """Separate a 16-item endpoint gate from common non-final steps."""
    if json.loads((reference/'input.json').read_text())!=json.loads((dst/'input.json').read_text()):
        raise ValueError('Cannot compare different inputs')
    prev = trajectory(reference)
    if not prev['converged'] or not now['converged']:
        raise ValueError('Require two converged trajectories')
    before,after = prev['steps'],now['steps']
    end = compare(before[-1]['ci'],after[-1]['ci'])
    end['rhf_error_Eh']=abs(prev['rhf_Eh']-now['rhf_Eh'])
    end['checks']+=1
    end['failed']+=int(end['rhf_error_Eh']>1.e-9)
    common = list(zip(before[:-1],after[:-1]))
    diag = dict(common=len(common))
    for name in ('energies','gaps'):
        exceeded=[]
        largest=0.
        for left,right in common:
            def values(item):
                e = item['ci']['energies_Eh']
                return e if name=='energies' else [e[j]-e[i] for i in range(5) for j in range(i+1,5)]
            pairs=list(zip(values(left),values(right)))
            largest=max(largest,max(abs(x-y) for x,y in pairs))
            if any(abs(x-y)>max(1.e-10*max(abs(x),abs(y)),1.e-11) for x,y in pairs):
                exceeded.append(left['iter'])
        diag[name]=dict(max_error_Eh=largest,exceeded=exceeded)
    def cost(r):
        items=r['steps']
        return dict(casscf_s=r['casscf_s'],wall_s=r['wall_s'],mean_macro_s=r['casscf_s']/len(items),
                    h2d=sum(m['ci']['host_h2d'] for m in items),
                    d2h=sum(m['ci']['host_d2h'] for m in items),vectors=r['vectors'],
                    sigma_s=r['sigma_s'],density_s=r['density_s'],ci_s=r['ci_s'],
                    scope_bytes=r['scope_peak_bytes'],sample_GiB=r['device_sample_GiB'])
    old, new = cost(prev),cost(now)
    change={k:round(100*(new[k]/v-1),3) for k,v in old.items() if v}
    return dict(terminal=end,intermediate=diag,old=old,new=new,change_pct=change)


if __name__=='__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--collect',type=Path,help='Scratch directory with job.log and macro-*')
    arg.add_argument('--compare',type=Path,help='Reference directory for an end-to-end GPU comparison')
    arg.add_argument('--results',type=Path,default=base/'full')
    arg.add_argument('--partial',action='store_true',help='Allow an incomplete trajectory in a progress report')
    args=arg.parse_args()
    if args.collect:
        collect(args.collect,args.results)
    report = trajectory(args.results)
    if not args.partial and not report['converged']:
        raise ValueError('Missing successful CASSCF exit')
    pairs = [('fast1','auto1'),('fast2','auto2'),('tail1','tail0'),('tail2','tail0'),
             ('ritz1','auto1'),('ritz2','auto2'),('ritz3','third')]
    records = read_samples(args.results)
    comparisons = {a:benchmark(records,a,b) for a,b in pairs
                   if a+'-overlap.txt' in records}
    cold = {key[:-4]:independent(args.results,records,int(key[4:-4])) for key in sorted(records)
            if re.fullmatch(r'cold\d+\.txt',key) and key[:-4]+'-overlap.txt' in records}
    result=dict(trajectory=report,comparisons=comparisons,independent=cold)
    if args.compare:
        result['paired']=paired(args.compare,args.results,report)
    print(json.dumps(result,indent=2,allow_nan=False))
    if args.compare and result['paired']['terminal']['failed']:
        raise ValueError('End-to-end GPU energies or gaps differ')
    if any(d['failed'] or d['min_diagonal']<1.-1.e-8 or d['rdm_checks']!=30 for d in cold.values()):
        raise ValueError('Investigate independent model roots')
