"""Collect fresh timings, or replay all spectrum and convergence checks offline."""
import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
LABELS = ('sto-3g', '6-31g', 'cc-pvdz', 'aug-cc-pvdz', 'cc-pvtz',
          'cas2', 'cas4', 'cas6', 'cas8', 'ci-xms', 'ci-second', 'ci-cubic')


def read(path):
    return json.loads(path.read_text())


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate(run):
    scan = read(HERE.parents[1] / 'torsion/ccpvdz/line43.json')
    settings = run['settings']
    require(all(int(v) == 1 for v in settings['threads'].values()), 'thread count')
    checks = {}
    summary = []

    def compare(label, x, y):
        require(len(x) == len(y) == 3 and all(map(math.isfinite, x+y)), 'nonfinite or incomplete')
        gap = lambda e: [b-a for a, b in combinations(e, 2)]
        for key, a, b in [('states', x, y), ('gaps', gap(x), gap(y))]:
            err = max(abs(i-j) for i, j in zip(a, b))
            record = checks.setdefault(label+'_'+key, dict(checked=0, failed=0, abs_fallback=0, max_Eh=0.))
            record['checked'] += 3
            record['max_Eh'] = max(record['max_Eh'], err)
            require(err <= 1.e-9, (label, key, err))

    for name in LABELS:
        d = run[name]
        m = d['meta']
        c = m['convergence']
        require(m['roots'] == 3 and m['n'] == m['closed'] + m['active'] + m['virtual']
                and 2*m['closed'] + m['electrons'] == 16 and m['aux'] == 232, name)
        require(c['orbital_residual'] <= 1.e-10 and len(c['fci_residuals']) == 3
                and max(c['fci_residuals']) <= 1.e-11, 'CAS residual')
        if name.startswith('ci-'):
            theta = scan['methods'][name[3:]]['theta_deg']
            point = next(p for p in scan['points'] if p['theta_deg'] == theta and p['twist_deg'] == 0.)
            for solver, tag in [('dyall', 'second'), ('xms', 'xms')]:
                compare('scan_'+tag, d['compact'][0][solver]['energies_Eh'], point['energies_Eh'][tag])
        else:
            require(c['rhf_residual'] < 1.e-11, 'RHF residual')
        for mode in ('original', 'compact'):
            require(len(d[mode]) == 1 + settings['samples'], 'sample count')
            for i, row in enumerate(d[mode]):
                y, x = row['dyall'], row['xms']
                compare('reference', y['reference_Eh'], m['archived_Eh'])
                require(y['residual'] < 1.e-7 and len(x['residuals']) == len(x['iterations']) == 3
                        and all(0 <= r < 1.e-10 for r in x['residuals'])
                        and all(0 < r <= 200 for r in x['iterations']), 'solver convergence')
                require(0 < y['solve_s'] < y['post_s']-y['transform_s'] and x['post_s'] > 0, 'timing')
                for solver in ('dyall', 'xms'):
                    if i:
                        compare('repeat_'+solver, row[solver]['energies_Eh'], d[mode][0][solver]['energies_Eh'])
                    if mode == 'compact':
                        compare('paired_'+solver, row[solver]['energies_Eh'], d['original'][i][solver]['energies_Eh'])
        rows = d['compact'][1:]
        pt = lambda solver, seq: 1000*median(r[solver]['post_s'] for r in seq)
        x, new, old = pt('xms', rows), pt('dyall', rows), pt('dyall', d['original'][1:])
        y = [r['dyall'] for r in rows]
        summary.append(dict(case=name, n=m['n'], virtual=m['virtual'], cas=f"{m['electrons']}in{m['active']}",
                            determinants=m['determinants'], macro=c['macro'],
                            iterations='/'.join(map(str, rows[0]['xms']['iterations'])),
                            xms_ms=x, original_ms=old, dyall_ms=new, dyall_over_xms=new/x,
                            transform_ms=1000*median(r['transform_s'] for r in y),
                            h0p1_ms=1000*median(r['profile']['0h1p']['seconds'] for r in y),
                            h0p2_ms=1000*median(r['profile']['0h2p']['seconds'] for r in y),
                            **{f'{s}_{f}_ms': 1000*fn(r[s]['post_s'] for r in rows)
                               for s in ('xms', 'dyall') for f, fn in [('min',min), ('max',max)]}))
    return summary, checks


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--collect', type=Path, help='run directory from measure.py')
    args = p.parse_args()
    args.out.mkdir(exist_ok=True)
    if args.collect:
        data = dict(settings=read(args.collect / 'settings.json'))
        for name in LABELS:
            data[name] = read(args.collect / name / 'times.json')
    else:
        data = read(HERE / 'records.json')
    rows, checks = validate(data)
    if args.collect:
        with (args.out / 'records.json').open('x') as f:
            print(json.dumps(data, allow_nan=False, separators=(',', ':')), file=f)
    with (args.out / 'checks.json').open('x') as f:
        print(json.dumps(checks, indent=2, allow_nan=False), file=f)
    with (args.out / 'times.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
