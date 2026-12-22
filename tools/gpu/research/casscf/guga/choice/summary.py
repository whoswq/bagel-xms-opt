"""Check cross-run consistency and summarize GPU-only comparisons."""
import argparse
import json
from pathlib import Path


def require(test, reason):
    if not test:
        raise ValueError(reason)


def samples(group):
    return {tag: run for tag, run in group['runs'].items() if '-gpu-' in tag}


def route(run):
    ci = run['ci']
    if ci['dense_solves']:
        return 'dense'
    graph = 'graph' in ci
    if ci['assembled']:
        return 'packed' if graph else 'csr'
    return 'indexed' if graph and ci.get('route', {}).get('mode') == 3 else (
        'graph' if graph else 'implicit')


def summary(root):
    groups = {}
    for file in ('small', 'large', 'decision', 'pressure'):
        data = json.loads((root / (file + '.json')).read_text())
        for variant, rows in data.items():
            for name, group in rows.items():
                require((variant, name) not in groups and group['performance_ready']
                        and group['accuracy_ok'], f'Incomplete or failed {variant}/{name}')
                groups[variant, name] = group
    print('case variant path count CASSCF(min/median/max) process CI+RDM CI_MiB all_MiB')
    measured = []
    for (v, name), g in groups.items():
        runs = samples(g)
        base = samples(groups['auto', name])
        require(runs.keys() == base.keys(), 'Unpaired samples')
        paths = {route(run) if v != 'split' else 'indexed' for run in runs.values()}
        require(len(paths) == 1, 'Mixed GPU routes')
        for tag, run in runs.items():
            a, b = run['metadata'], base[tag]['metadata']
            require(all(a[k] == b[k] for k in ('gpu', 'cpus', 'settings', 'table')), 'Different run profile')
            require(run['guess']['sources'] == base[tag]['guess']['sources'], 'Different initial orbitals')
            require(run['ci']['solves'] == run['macros'] and run['ci']['rdm'] == run['macros']+1,
                    'Missing device CI or RDM work')
            if v in ('modest', 'tight'):
                control = 'limited' if v == 'modest' else 'floor'
                other = samples(groups[control, name])[tag]
                a, b = run['ci']['route'], other['ci']['route']
                require(a['room'] == b['room'] == a['limit'] == b['limit'], 'Different CI ceilings')
                require(max(run['vs_limited'][key] for key in ('states_Eh', 'gaps_Eh')) <= g['energy_atol_Eh'],
                        'Limited GPU terminal differences outside tolerance')
            if v != 'auto':
                require(max(run['vs_auto'][key] for key in ('states_Eh', 'gaps_Eh')) <= g['energy_atol_Eh'],
                        'GPU terminal differences outside tolerance')
        measured.extend(runs.values())
        t, m = g['gpu_timing_s'], g['medians']
        print(name, v, paths.pop(), len(runs), '/'.join(str(t['casscf_s'][k])
              for k in ('minimum', 'median', 'maximum')), t['wall_s']['median'],
              m['ci_rdm_s'], *(round(m[k]/2**20, 2) for k in ('during_peak', 'peak_bytes')))
    print('GPU solves', len(measured), 'rejections', sum(r['rejected'] for r in measured),
          'minimum adjacent gap', min(r['minimum_adjacent_gap_Eh'] for r in measured))
    for key in ('rhf', 'states', 'gaps', 'eri'):
        checks = [g['checks'][key] for g in groups.values()]
        err = max(r['eri']['norm_error'] for r in measured) if key == 'eri' else max(c['max_error_Eh'] for c in checks)
        print(key, 'max', err, {k: sum(c[k] for c in checks) for k in
                                ('count', 'failed', 'abs_fallback', 'missing')})
    direct = [r['vs_auto'] for r in measured if 'vs_auto' in r]
    constrained = [r['vs_limited'] for r in measured if 'vs_limited' in r]
    intermediate = [x for r in measured for x in r['intermediate'].values()]
    for key in ('states', 'gaps'):
        print('max vs GPU', key, max(x[key+'_Eh'] for x in direct))
        print('max vs constrained GPU', key, max(x[key+'_Eh'] for x in constrained))
        for ref, data in [('CPU', intermediate), ('GPU', direct), ('constrained', constrained)]:
            print(ref, key, 'steps', sum(x[key]['common_steps'] for x in data),
                  'over', sum(x[key]['steps_over'] for x in data),
                  'max', max(x[key]['max_abs_Eh'] for x in data))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('results', type=Path)
    summary(ap.parse_args().results)
