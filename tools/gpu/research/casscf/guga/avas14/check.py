"""Check the matched SA3 inputs, selected space, convergence and paired GPU results."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

from matched import HERE, spec
from settings import CASES, FINAL_EH, INPUTS, require, template, write_report
from audit import read_guess
sys.path.insert(0, str(HERE.parent))
from wide.report import collect, once
from trials.summary import wide

SOURCE = INPUTS / 'dz14/input.json'
VARIANTS = ('stream', 'reuse14')


def read(path):
    return json.loads(path.read_text())


def verify_spec(job):
    source = template('dz', gpu=True)
    require(len(job['bagel']) == len(source['bagel']) == 4, 'Missing blocks')
    changed = {}
    for x, y in zip(source['bagel'], job['bagel']):
        for k in sorted(x.keys() | y.keys()):
            if k not in x or k not in y or x[k] != y[k]:
                changed[x['title'] + '.' + k] = [x.get(k), y.get(k)]
    require(changed == {'active_guess.nelec':[10,14], 'active_guess.nact':[10,14],
                        'casscf.nstate':[5,3], 'casscf.csf_table':['cas10-10.bgcsf','cas14-14.bgcsf']}
            and job == spec(), 'Unexpected change from benchmark')
    return changed


def audit(folder, variant):
    run = collect(folder, None, source=SOURCE)
    log = (folder/'run.log').read_text()
    mol, hf, guess, cas = spec()['bagel']
    require(0 < run['rhf_iterations'] <= hf['maxiter'] and
            all(0 <= c['iterations'] <= cas['maxiter_fci'] for c in run['ci_checks']),
            'RHF or CI iteration limit')
    require(run['threads'] == CASES['dz14'].threads and 'using 8 threads per process' in log and
            'CUDA DF-RHF device=0 n=256 aux=1256 ' in log and ' match=0' not in log,
            'Unexpected thread count or GPU path')
    require('adaptive_fci_thresh=off' in log and 'CASOPT_ORBITAL_EXTRAPOLATION' not in log and
            run['map'].startswith('compact=1 ') and bool(run.get('recycle')) == (variant=='reuse14'),
            'Unexpected optimizer or CI variant')
    run['cpus'] = read(folder/'config.json')['cpus']
    run['thresholds'] = {k:cas[k] for k in ('thresh','thresh_fci','thresh_micro','thresh_microstep')}
    run['guess'] = g = read_guess(folder/'guess.json','dz14',guess,run['rhf_Eh'])
    mos = read(folder/'guess.json')['orbitals'][g['nclosed']:g['nclosed']+guess['nact']]
    require(len(mos)==14 and g['nclosed']==41 and g['occupied_candidates']==g['virtual_candidates']==7 and
            all(m['source']=='avas' and not m['auto_filled'] and m['weight']>=guess['threshold'] for m in mos),
            'Unexpected active orbitals')
    g['active_orbitals'] = mos
    run['min_gap_Eh'] = min(s['states_Eh'][i+1]-s['states_Eh'][i] for s in run['steps'] for i in (0,1))
    run['work'] = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)\b',run['gpu']['CUDA_CI'])}
    run['tracked_peak_bytes'] = int(once(r'CI_MEMORY .*during_peak=(\d+)',log))
    require(int(once(r'CUDA_CAS_HESSIAN steps=(\d+)',log)) == int(run['profile']['micros']),
            'Missing orbital response steps')
    size, norm, fallback, failed = once(
        r'CUDA_CAS_ERI checked=(\d+) .*norm_error=(\S+) abs_fallback=([01]) failed=([01])',log)
    require(int(size)==guess['nact']**4 and 0<=float(norm)<math.inf, 'Missing ERI tensor')
    run['eri'] = dict(elements=int(size),norm_error=float(norm),abs_fallback=int(fallback),failed=int(failed))
    return run

def summarize(rows):
    def stats(values):
        return dict(median=median(values),minimum=min(values),maximum=max(values))
    steps = Counter((r['rhf_iterations'], int(r['profile']['macros']), int(r['profile']['micros']),
                     r['timing']['rejected']) for r in rows)
    result = dict(repeats=len(rows), same_steps=len(steps)==1, steps=[[*key,n] for key,n in steps.items()])
    for k in ('casscf_s','elapsed_s','observed_device_MiB','observed_host_KiB','tracked_peak_bytes'):
        result[k] = stats([r[k] for r in rows])
    for k in ('setup','fci_rdm','micro'):
        result[k+'_s'] = stats([float(r['profile'][k]) for r in rows])
    for k in ('iterations','davidson_images','davidson_restarts','schur_images','model_audit_images'):
        result[k] = stats([r['work'][k] for r in rows])
    return result


def compare(root, count, reference_path=None):
    changes = verify_spec(read(SOURCE))
    # The CPU benchmark shares the entire RHF input. Its subsequent SA5
    # energies are for a different active problem and cannot be compared.
    runs = {key:[] for key in VARIANTS}
    first_input = read(root/'stream/input.json')
    for variant in VARIANTS:
        for i in range(1,count+1):
            folder = root/(variant if i==1 else f'{variant}-{i}')
            require(read(folder/'input.json')==first_input, 'Input mismatch')
            runs[variant].append(audit(folder,variant))
    all_runs = runs['stream'] + runs['reuse14']
    base = all_runs[0]
    require(all(r['cpus']==base['cpus'] and r['guess']['active_orbitals']==base['guess']['active_orbitals']
                for r in all_runs), 'Different CPU binding or starting orbitals')
    paired = [wide(a,b) for a,b in zip(runs['stream'],runs['reuse14'],strict=True)]
    checks = [wide(base,r) for r in all_runs[1:]]
    final = {k:{field:sum(x['final'][k][field] for x in paired) for field in
                ('count','failed','abs_fallback')} for k in ('rhf','states','gaps')}
    final['eri'] = dict(count=len(all_runs),failed=sum(r['eri']['failed'] for r in all_runs),
                        abs_fallback=sum(r['eri']['abs_fallback'] for r in all_runs),
                        max_norm=max(r['eri']['norm_error'] for r in all_runs))
    state_diff = max(abs(v) for d in checks for v in d['states_Eh'])
    gap_diff = max(abs(v) for d in checks for v in d['gaps_Eh'].values())
    hf = None
    if reference_path:
        reference = read(reference_path)['split-strict']['dz']['runs']
        cpu_hf = reference['dz-cpu']['rhf_Eh']
        gpu_hf = reference['dz-gpu-1']['rhf_Eh']
        hf_delta = [abs(r['rhf_Eh']-cpu_hf) for r in all_runs]
        hf = dict(reference_cpu_Eh=cpu_hf, max_cpu_difference_Eh=max(hf_delta),
                  max_gpu_difference_Eh=max(abs(r['rhf_Eh']-gpu_hf) for r in all_runs),
                  count=len(hf_delta), failed=sum(d>FINAL_EH for d in hf_delta), abs_fallback=0)
    results = dict(changes_from_dz=changes, cpu_reference_available=False,
                   benchmark_rhf=hf,
                   paired_checks=final, paired=paired, min_gap_Eh=min(r['min_gap_Eh'] for r in all_runs),
                   versus_first=dict(max_state_Eh=state_diff,max_gap_Eh=gap_diff,failed=sum(c['failed'] for c in checks)),
                   summary={k:summarize(rows) for k,rows in runs.items()}, runs=runs)
    results['gpu_ok'] = ((hf is None or not hf['failed']) and all(not q['failed'] for q in final.values())
                         and not results['versus_first']['failed'])
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--reference', type=Path, help='Optional archived dz trial samples.json for RHF')
    p.add_argument('--pairs', type=int, default=CASES['dz14'].repeats)
    p.add_argument('--single', choices=VARIANTS, help='Check one run directory without pairing')
    args = p.parse_args()
    if args.single:
        verify_spec(read(SOURCE))
        run = audit(args.root, args.single)
        write_report(args.output,run)
        sys.exit(int(run['eri']['failed']))
    require(args.pairs>0,'No paired runs')
    report = compare(args.root,args.pairs,args.reference)
    write_report(args.output,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('paired','runs')}))
    sys.exit(0 if report['gpu_ok'] else 1)
