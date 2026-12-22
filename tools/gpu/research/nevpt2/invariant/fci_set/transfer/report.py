"""Recompute per-point errors and panel means in mEh without rerunning electronic structure."""
from argparse import ArgumentParser
import json
from math import fsum, isfinite, sqrt
from pathlib import Path

METHODS = ('reference', 'balanced', 'full', 'xms')


def errors(row, key):
    ref = row['fci']['energies_Eh']
    e = row[key]['cas_Eh' if key == 'reference' else 'energies_Eh']
    if not (len(e) == len(ref) == 2 and all(map(isfinite, ref + e))):
        raise ValueError('Invalid spectrum for ' + row['key'])
    a, b = (1000 * (x - y) for x, y in zip(e, ref))
    return a, b, b - a


def report(record):
    rows = record['points']
    if len({row['key'] for row in rows}) != 12 or len(rows) != 12 or any(r['failures'] for r in rows):
        raise ValueError('Incomplete panel')
    print('Signed gaps in mEh   class    ', *METHODS)
    matched, original = [], []
    for row in rows:
        check = row['model_check']
        status = ('matched' if min(check['principal_weights']) >= record['projector_cutoff']
                  and check['third_gap_Eh'] >= record['third_gap_Eh'] else 'flagged')
        if check['status'] != status:
            raise ValueError('Inconsistent projector status')
        if status == 'matched':
            matched.append(row)
            if not row.get('initial_fci_failure'):
                original.append(row)
        print(f"{row['key']:14s} {status:9s}", *(f'{errors(row, k)[2]:10.6f}' for k in METHODS))
    print('Sample N method      MAE(S0)   MAE(S1)   MAE(gap)  RMSE(gap) Max(gap)')
    groups = dict(all=rows, matched=matched, original=original)
    for species in dict.fromkeys(row['species'] for row in rows):
        groups[species] = [row for row in matched if row['species'] == species]
    for name, group in groups.items():
        n = len(group)
        for key in METHODS:
            e0, e1, gaps = zip(*(errors(row, key) for row in group))
            means = [fsum(map(abs, x)) / n for x in (e0, e1, gaps)]
            rms = sqrt(fsum(g * g for g in gaps) / n)
            print(f'{name:12s} {n:2d} {key:9s}', *(f'{x:9.6f}' for x in [*means, rms, max(map(abs, gaps))]))
        margin = [[abs(x) - abs(y) for x, y in zip(errors(r, 'xms'), errors(r, 'balanced'))]
                  for r in group]
        print('  S0, S1 and gap counts (balanced, XMS, ties)',
              *[(sum(x > 1.e-6 for x in z), sum(x < -1.e-6 for x in z),
                 sum(abs(x) <= 1.e-6 for x in z)) for z in zip(*margin)])
    print('Largest absolute contraction gap error in microhartree',
          max(abs(errors(r, 'balanced')[2] - errors(r, 'full')[2]) * 1000 for r in rows))


def expanded(record):
    rows = record['points']
    if [r['key'] for r in rows] != [f'LiH2plus-{i}' for i in range(1, 5)]:
        raise ValueError('Incomplete enlarged-space diagnostic')
    print('SA3 minimum weight   pair', min(r['pair_weights'][-1] for r in rows),
          '  triple', min(r['triple_weights'][-1] for r in rows))
    print('SA3 LiH2+ gap MAE (mEh)    S1-S0    S2-S1')
    for key in METHODS[1:]:
        delta = [[a-b for a, b in zip(row[key]['energies_Eh'], row['fci_Eh'])] for row in rows]
        mae = [1000 * fsum(abs(d[j] - d[j-1]) for d in delta) / len(rows) for j in (1, 2)]
        print(f'{key:24s}', *(f'{x:8.5f}' for x in mae))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, default=Path(__file__).with_name('raw.json'))
    p.add_argument('--expanded', type=Path, default=Path(__file__).with_name('expanded.json'))
    args = p.parse_args()
    report(json.loads(args.raw.read_text()))
    expanded(json.loads(args.expanded.read_text()))
