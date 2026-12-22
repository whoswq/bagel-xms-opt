"""Recheck the saved GPU comparisons and summarize changes in work and traffic."""
import json
import math
from pathlib import Path
import re

from summary import compare,run,read_samples

base = Path(__file__).resolve().parent / 'results'
new = base / 'schedule'


def field(text,name,cast=float):
    match = re.search(r'\b'+name+r'=(\S+)',text)
    if not match:
        raise ValueError(f"Missing {name}")
    return cast(match[1])


def checked(path):
    text = path.read_text()
    if 'failed=0 abs_fallback=0' not in text:
        raise ValueError(f'Failed checks in {path.name}')
    return field(text,'checks',int)


def report():
    old, logs = read_samples(base), read_samples(new)
    checks = checked(logs['fixed.txt'])+checked(logs['gram.txt'])
    runs = {}
    cases=[('recheck','reduced-host'),('fresh','host75'),('repeat','warm75'),
           ('auto1','host75'),('auto2','warm75')]
    for label,reference in cases:
        before,after = old[reference+'.txt'],logs[label+'.txt']
        original,current = run(before),run(after)
        text = after.read_text()
        result = compare(original,current)
        if result['failed'] or current['scope_peak_bytes']>current['limit_bytes']:
            raise ValueError(label)
        checks += result['checks']
        entry = dict(validation=result,run=current)
        for name in ('prefetched','reused','restart_images','keep_q','keep_h','saved_bytes'):
            entry[name] = field(text,name,int)
        for name in ('wall_s','host_h2d','host_d2h','vectors','rss_bytes','ci_s','density_s'):
            entry[name+'_change_pct'] = round(100*(current[name]/original[name]-1),3)
        if label!='recheck':
            checks += checked(logs[label+'-rdm.txt'])
            overlap = logs[label+'-overlap.txt'].read_text()
            weights = [[float(x) for x in row.split('weight=')[0].split()] for row in overlap.splitlines()
                       if 'weight=' in row]
            if len(weights)!=5 or any(len(v)!=5 or not math.isclose(abs(v[i]),1.,abs_tol=1e-8)
                                      for i,v in enumerate(weights)):
                raise ValueError(f'Check state order in {label}')
            entry['retained'] = field(overlap,'mean_retained')
        shifts = [abs(float(x)) for x in re.findall(r'rayleigh_shift=(\S+)',text)]
        if len(shifts)!=5 or not max(shifts)<1.e-11:
            raise ValueError(f'Incomplete Ritz audit for {label}')
        entry['max_shift_Eh'] = max(shifts)
        runs[label]=entry
    for label,reference in [('gram-cold','fresh'),('gram-warm','repeat')]:
        current=run(logs[label+'.txt'])
        result=compare(runs[reference]['run'],current)
        if result['failed'] or current['iterations']!=1:
            raise ValueError('Check the replayed CI roots')
        checks+=result['checks']+checked(logs[label+'-fixed.txt'])+checked(logs[label+'-rdm.txt'])
        runs[label]=dict(validation=result,run=current)
    samples={}
    for name,labels in [('pair',('fresh','repeat')),('auto',('auto1','auto2'))]:
        data=(new/(name+'.tsv')).read_text().splitlines()[1:]
        peak=max(int(row.split()[1]) for row in data)*1024
        total=sum(runs[key]['run']['limit_bytes'] for key in labels)
        if not 0<peak<=total<=100_000_000_000:
            raise ValueError('Unexpected memory usage')
        if max(int(row.split()[2]) for row in data)!=2:
            raise ValueError('No concurrent samples')
        samples[name]=dict(sum_limit_bytes=total,sample_rss_bytes=peak)
    plans={}
    for block in logs['previews.txt'].read_text().split('case=')[1:]:
        key=block.split()[0]
        plans[key]={name:field(block,name,int) for name in
                    ('limit_bytes','resident','selected','keep_q','keep_h','pin_q','pin_h')}
        if field(block,'exit_code',int)!=0:
            raise ValueError(key)
    if not plans['shared_link']['selected']<plans['default']['selected'] or \
       plans['no_pin']['pin_q'] or plans['no_pin']['pin_h'] or \
       plans['no_spill']['selected']!=plans['no_spill']['resident'] or \
       plans['gpu_cap']['resident']>=plans['default']['resident'] or \
       plans['host_cap']['selected']>=plans['default']['selected']:
        raise ValueError('Missing response to an external constraint')
    return dict(runs=runs,checks=checks,failed=0,plans=plans,memory=samples)


if __name__=='__main__':
    print(json.dumps(report(),indent=2,allow_nan=False))
