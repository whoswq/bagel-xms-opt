"""Recheck saved energies, gaps, operators and convergence before producing the comparison tables."""
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parent
XMS = ROOT.parent / 'xms/current/results'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(name):
    return json.loads((ROOT / (name + '.json')).read_text())


def compare(a, b):
    def spectrum(v):
        x, y = v
        return np.array([x, y, y - x])

    err = np.abs(spectrum(a) - spectrum(b))
    require(np.all(err <= 1.0e-9), f'states or gap differ by {err}')
    return err


def checks(name, audits):
    result = {}
    for key in ('states', 'gaps', 'model', 'sectors', 'diagnostics'):
        items = [row[key] for row in audits]
        n = sum(v['checked'] for v in items)
        fail, fallback = [
            sum(len(v[k]) if isinstance(v[k], list) else v[k] for v in items)
            for k in ('failed', 'abs_fallback')
        ]
        err = max(v['max_abs_Eh'] if 'max_abs_Eh' in v else max(v['errors'].values()) for v in items)
        require(n > 0 and not fail and np.isfinite(err), f'{name} {key}')
        result[key] = dict(checked=n, failed=fail, abs_fallback=fallback, max_abs=err)
    return result


def validate():
    cases = ('lih', 'water', 'h2co', 'h2co8')
    first = load('balanced')['cases']
    high = load('extended')['cases']
    local = load('local')['cases']
    fine = load('local_extended')['cases']
    cpu = {r['case']: r for r in json.loads((XMS / 'steady.json').read_text())['results']}
    chains = {k: load(k) for k in ('chain', 'warm_repeat', 'fresh')}
    large = load('large_gpu')
    audit = {}
    for key, items in [('balanced', first), ('extended', high)]:
        audit[key] = checks(key, [items[c]['cuda']['audit'] for c in cases])
    audit['large'] = checks('large', [large['audit']])
    audit['fixtures'] = checks('fixtures', [v['vs_cpu'] for v in load('properties')['cases'].values()])
    audit['independent_moments'] = checks(
        'independent_moments', [items[k]['moments']['audit'] for items in (local, fine) for k in cases]
    )
    require(large['devices'] == 1 and large['dim'] == 63504 and large['paired'], 'large case')
    compare(load('large_cpu')['first']['energies'], large['first']['energies'])
    compare(load('large_reduced_cpu')['first']['energies'], large['first']['energies'])
    runs = []
    for tsv in ('xms_1t.tsv', 'xms_4t.tsv', 'xms10.tsv'):
        with (ROOT / tsv).open() as f:
            for v in csv.DictReader(f, delimiter='\t'):
                require(
                    float(v['max_abs_Eh']) < 1.0e-9 and float(v['max_residual']) < 1.0e-10, 'SMITH archive'
                )
                if v['mode'] == 'audit-csf':
                    require(int(v['checks']) > 0, 'missing GPU audit')
                runs.append(v)
    audit['xms_replay'] = dict(
        max_abs_Eh=max(float(v['max_abs_Eh']) for v in runs),
        max_residual=max(float(v['max_residual']) for v in runs),
        checked=sum(int(v['checks']) for v in runs),
        abs_fallback=sum(int(v['abs_fallback']) for v in runs),
    )
    xms = {r['case']: [float(r[k]) for k in ('E0_Eh', 'E1_Eh')] for r in runs if r['mode'] == 'gpu-csf'}
    differences = []
    times = []
    for name in cases:
        data = first[name]
        reference = local[name]
        for archive, gpu in ((reference, data), (fine[name], high[name])):
            compare(archive['cpu']['energies_Eh'], gpu['cuda']['energies_Eh'])
        for group, record in chains.items():
            require(record['fresh'] == (group == 'fresh'), 'wrong timing mode')
            point = record['cases'][name]
            for method in ('dyall', 'xms'):
                measured = point[method]['samples']
                require(len(measured) == record['repeat'] + int(group != 'fresh'), 'missing samples')
                for sample in measured:
                    differences.append(compare(sample['reference_Eh'], data['cas_Eh']))
                    expected = data['cpu']['energies_Eh'] if method == 'dyall' else xms[name]
                    differences.append(compare(sample['energies_Eh'], expected))
                    require(
                        max(sample['fci_residual']) <= 1.0e-11 and sample['rhf_residual'] < 1.0e-11,
                        'SA2 reference',
                    )
                    if method == 'xms':
                        require(
                            max(sample['pt_residual']) < 1.0e-10 and sample['cuda_stages'], 'XMS convergence'
                        )
                    else:
                        require(sample['residual_Eh'] < 1.0e-7 and sample['spin_pair'], 'Dyall convergence')
                steady = measured if group == 'fresh' else measured[1:]
                for key, t in point[method]['median_s'].items():
                    require(0 <= t == median(v[key] for v in steady), key)
        full = reference['full']['gap_Eh']
        row = dict(
            case=name,
            nact=reference['nact'],
            xms_gap_Eh=xms[name][1] - xms[name][0],
            full_gap_Eh=full,
            balanced_gap_Eh=data['cpu']['gap_Eh'],
            extended_gap_Eh=high[name]['cpu']['gap_Eh'],
            balanced_error_uEh=(data['cpu']['gap_Eh'] - full) * 1.0e6,
            extended_error_uEh=(high[name]['cpu']['gap_Eh'] - full) * 1.0e6,
        )
        for method, host in [('dyall', 'df'), ('xms', 'xms')]:
            stages = chains['chain']['cases'][name][method]
            steady = stages['samples'][1:]
            for scope, key in [('post', 'post_s'), ('total', 'elapsed_s')]:
                values = [1000 * v[key] for v in steady]
                for tag, fun in [('median', median), ('min', min), ('max', max)]:
                    row[f'{method}_{scope}_{tag}_ms'] = fun(values)
            row[method + '_fresh_ms'] = 1000 * chains['fresh']['cases'][name][method]['median_s']['process_s']
            row[method + '_cpu_post_ms'] = 1000 * cpu[name]['warm_median_s'][host]['post_s']
        times.append(row)
    audit['chain_vs_fixed'] = dict(
        checked_spectra=len(differences), max_abs_Eh=np.max(differences, axis=0).tolist()
    )
    return times, audit


if __name__ == '__main__':
    rows, summary = validate()
    with (ROOT / 'timings.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / 'audit.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    for key, values in summary.items():
        print(key, values)
