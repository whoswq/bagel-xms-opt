"""Compact tables from the audited samples. Keep accuracy and timing separate."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'stable'))
from audit import trajectory
from settings import FINAL_EH, require, write_report


def wide(base, current):
    require(base['weights']==current['weights'] and base['input']==current['input']
            and base.get('thresholds')==current.get('thresholds')
            and base['gpu_count']==current['gpu_count']==1, 'Inconsistent large-space input')
    require(current.get('map','').startswith('compact=1 '), 'No map compression')
    def steps(run):
        return {r['macro']:r['states_Eh'] for r in run['steps'][:-1]}
    result = trajectory(steps(base), steps(current))
    result['states_Eh'] = [a-b for a,b in zip(current['states_Eh'],base['states_Eh'],strict=True)]
    result['gaps_Eh'] = {k:v-base['gaps_Eh'][k] for k,v in current['gaps_Eh'].items()}
    result['average_Eh'] = current['average_Eh'] - base['average_Eh']
    result['rhf_Eh'] = current['rhf_Eh'] - base['rhf_Eh']
    require(len(result['states_Eh']) == len(result['gaps_Eh']) == 3, 'Missing SA3 state or gap')
    fields = dict(rhf=[result['rhf_Eh']], states=result['states_Eh'], gaps=result['gaps_Eh'].values())
    result['final'] = {k:dict(count=len(values), failed=sum(not abs(x)<=FINAL_EH for x in values),
                              abs_fallback=0) for k,values in fields.items()}
    result['failed'] = sum(v['failed'] for v in result['final'].values())
    result['gpu_comparison_ok'] = result['failed']==0
    result['cpu_reference_available'] = False
    return result


def summarize(db):
    groups, runs = [], []
    print('case variant N usable macro/micro CASSCF [lo,hi] CI+RDM images peak_MiB GPU_dE GPU_dgap')
    for v,cases in db.items():
        for name,g in cases.items():
            groups.append(g)
            samples = [r for tag,r in g['runs'].items() if '-gpu-' in tag]
            runs.extend(samples)
            if not samples:
                print(name, v, g['invalid'])
                continue
            m = g['medians']
            times = [r['casscf_s'] for r in samples]
            print(name,v,len(samples),g['performance_ready'],sorted({(r['macros'],r['micros']) for r in samples}),
                  m['casscf_s'],[min(times),max(times)],m['ci'],m['images'],round(m['mib'],1),
                  *(f"{max(r.get('vs_split',{}).get(k,0.) for r in samples):.3g}" for k in ['states_Eh','gaps_Eh']))
    results = dict(solves=len(runs), invalid=sum(len(g['invalid']) for g in groups),
                   rejected=sum(r['rejected'] for r in runs), min_gap=min(r['minimum_adjacent_gap_Eh'] for r in runs),
                   changed_sources=sum(not r.get('same_guess',True) for r in runs),
                   extrapolated_steps=sum(r['extrapolated_steps'] for r in runs),
                   solvers=dict(Counter(r['CUDA_CI_PLAN']['solver'] for r in runs)))
    for k in ('rhf','states','gaps','eri'):
        values=[g['checks'][k] for g in groups]
        results[k]={j:sum(c[j] for c in values) for j in ('count','failed','missing','abs_fallback')}
        results[k]['maximum']=(max(r['eri']['norm_error'] for r in runs) if k=='eri'
                               else max(c['max_error_Eh'] for c in values))
    cpu=[t for r in runs for t in r['intermediate'].values()]
    gpu=[r['vs_split'] for r in runs if 'vs_split' in r]
    for k in ('states','gaps'):
        for target,series in [('cpu',cpu),('gpu',gpu)]:
            key=target+'_steps_'+k
            results[key]={j:sum(t[k][j] for t in series) for j in ('common_steps','steps_over','abs_fallback')}
            results[key]['maximum']=max(t[k]['max_abs_Eh'] for t in series)
        results['gpu_final_'+k] = dict(maximum=max(t[k+'_Eh'] for t in gpu),
                                       samples_failed=sum(t[k+'_Eh']>FINAL_EH for t in gpu))
    print(json.dumps(results))
    return results


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    ap.add_argument('--save',type=Path)
    args=ap.parse_args()
    read=lambda name: json.loads((args.directory/(name+'.json')).read_text())
    report = summarize(read('samples'))
    if args.save:
        write_report(args.save,report)
