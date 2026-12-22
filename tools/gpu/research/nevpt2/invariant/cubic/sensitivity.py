"""Matched-pair sensitivity and directional summaries. Use the original fixed grids."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from cubic.panel import Cubic, TABLE, require, state_check

RESULTS = BASE / 'cubic/results'


def summary():
    samples = json.loads((RESULTS / 'derivatives.json').read_text())['points']
    delta = {k: np.abs([np.diff(p['errors'][k][:2])[0] for p in samples]) for k in samples[0]['errors']}
    for k, x in delta.items():
        print(k, 'gap gradient MAE', x.mean(), 'wins', int((x < delta['xms']).sum()))
    with (RESULTS / 'points.csv').open() as f:
        rows = list(csv.DictReader(f))
    for panel in ('original', 'transfer'):
        group = [p for p in rows if p['panel'] == panel and p['status'] == 'matched']
        require(len(group) == (34 if panel == 'original' else 11), panel)
        names = np.array([p['key'].split('-')[0] for p in group])

        def gaps(k):
            return np.array([float(p[k + '_S1_Eh']) - float(p[k + '_S0_Eh']) for p in group])

        v = 1.0e3 * (np.abs(gaps('xms') - gaps('fci')) - np.abs(gaps('cubic') - gaps('fci')))
        print(
            panel,
            'XMS minus cubic gap MAE omitting each species, mEh',
            {k: round(v[names != k].mean(), 5) for k in sorted(set(names))},
        )
        print(
            'max contraction change in gap, microhartree',
            1.0e6 * max(abs(gaps('full_cubic') - gaps('cubic'))),
        )


def run(root):
    rows = json.loads((TABLE / 'raw.json').read_text())['points']
    out = []
    for row in rows:
        with np.load(root / row['key'] / 'input.npz') as z:
            data = dict(z)
        plan = None
        for s, order2, ref in [(25.0, 's25', 'xms01'), (100.0, 'balanced', 'xms'), (400.0, 's400', 'xms03')]:
            model = Cubic(data, s=s, plan=plan)
            plan = model.plan
            state_check(np.linalg.eigvalsh(model.second), row[order2]['energies_Eh'])
            require(max(row[ref]['residuals']) <= 1.0e-10, 'XMS residual')
            out.append(
                dict(
                    key=row['key'],
                    status=row['model_check']['status'],
                    s=s,
                    shift_Eh={'xms01': 0.1, 'xms': 0.2, 'xms03': 0.3}[ref],
                    xms_gap_error_mEh=1000
                    * (np.ptp(row[ref]['energies_Eh']) - np.ptp(row['fci']['energies_Eh'])),
                    cubic_gap_error_mEh=1000 * (np.ptp(model.energies) - np.ptp(row['fci']['energies_Eh'])),
                )
            )
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path)
    p.add_argument('--out', type=Path, default=RESULTS / 'sensitivity.csv')
    a = p.parse_args()
    if a.root:
        data = run(a.root)
        with a.out.open('x', newline='') as f:
            w = csv.DictWriter(f, list(data[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(data)
    with a.out.open() as f:
        matched = [r for r in csv.DictReader(f) if r['status'] == 'matched']
    for s in (25.0, 100.0, 400.0):
        subset = [r for r in matched if float(r['s']) == s]
        require(len(subset) == 34, 'incomplete sensitivity grid')
        print(
            's, shift, cubic and XMS MAEs in mEh',
            s,
            subset[0]['shift_Eh'],
            *[np.mean([abs(float(r[k + '_gap_error_mEh'])) for r in subset]) for k in ('cubic', 'xms')]
        )
    summary()
