"""Compare fixed second- and third-order models against the archived FCI and XMS spectra."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from pyscf import fci

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from cubic import Cubic, integrals
from verify import compare, require, state_check

TABLE = BASE / 'fci_set'


def oracle(model):
    """Independent PySCF molecular sigma in the complete determinant space, only for tests."""
    s = model._ref
    ne = tuple(i + s.p for i in s.occ)
    dims = tuple(fci.cistring.num_strings(s.n, i) for i in ne)
    require(np.prod(dims) <= 500000, 'test oracle too large')
    ids = np.ravel_multi_index(
        tuple(fci.cistring.strs2addr(s.n, i, k.copy()) for i, k in zip(ne, s.masks[len(s.c) :].T)), dims
    )
    c, h, g = integrals(s)
    op = fci.direct_spin1.absorb_h1e(h, g, s.n, ne, 0.5)

    def action(x):
        y = np.zeros(np.prod(dims))
        y[ids] = x
        return fci.direct_spin1.contract_2e(op, y.reshape(dims), s.n, ne).ravel()[ids] + c * x

    return np.column_stack([action(x) for x in model.x.T])


def read_inputs(root, transfer, supplemental=None):
    supplemental = supplemental or root
    panels = [
        ('original', root, TABLE / 'raw.json', 35),
        ('tracked', supplemental / 'tracked', TABLE / 'supplemental/tracked.json', 5),
        ('control', supplemental / 'control', TABLE / 'supplemental/control.json', 20),
    ]
    if transfer:
        panels.append(('transfer', transfer, TABLE / 'transfer/raw.json', 12))
    for panel, folder, record, n in panels:
        rows = json.loads(record.read_text())['points']
        require(len(rows) == len({row['key'] for row in rows}) == n, panel)
        for row in rows:
            with np.load(folder / row['key'] / 'input.npz') as f:
                yield panel, row, dict(f)


def point(panel, row, data):
    x = Cubic(data)
    full = Cubic(data, order=0, plan=x.plan)
    info = row['model_check']
    require(max(row['xms']['residuals']) <= 1.0e-10, 'unconverged XMS')
    require(row['reference']['orbital_residual'] <= 1.0e-10, 'unconverged reference')
    p = dict(
        panel=panel,
        key=row['key'],
        status=info['status'],
        weight=min(info['principal_weights']),
        ext=len(x.x),
        cas_residual_Eh=x.residual,
        X_norm=np.linalg.norm(x.x),
    )
    for label, m in [('balanced', x), ('full', full)]:
        audit = state_check(np.linalg.eigvalsh(m.second), row[label]['energies_Eh'])
        p[label + '_check_Eh'] = max(v['max_abs_Eh'] for v in audit.values())
    op = compare(x.image, oracle(x))
    p.update(
        action_diff_Eh=op['error'],
        abs_fallback=op['abs_fallback'],
        failed=op['failed'],
        third00_Eh=x.third[0, 0],
        third01_Eh=x.third[0, 1],
        third11_Eh=x.third[1, 1],
    )
    for label in ['fci', 'xms', 'balanced', 'cubic', 'full_cubic']:
        if label in ('cubic', 'full_cubic'):
            e = (x if label == 'cubic' else full).energies
        else:
            e = row[label]['energies_Eh']
        require(len(e) == 2 and np.isfinite(e).all() and e[0] <= e[1], label)
        p[label + '_S0_Eh'], p[label + '_S1_Eh'] = e
    return p


def groups(rows):
    raw = [r for r in rows if r['panel'] == 'original']
    match = [r for r in raw if r['status'] == 'matched']
    tracked = [r for r in raw if not r['key'].startswith('H2O-')] + [
        r for r in rows if r['panel'] == 'tracked'
    ]
    yield 'original', raw
    yield 'matched', match
    yield 'tracked', tracked
    yield 'basis_control', [r for r in rows if r['panel'] == 'control']
    new = [r for r in rows if r['panel'] == 'transfer']
    if new:
        yield 'transfer', new
        yield 'transfer_matched', [r for r in new if r['status'] == 'matched']
    for species in sorted({r['key'].split('-')[0] for r in match + new}):
        yield species, [
            r for r in match + new if r['key'].startswith(species + '-') and r['status'] == 'matched'
        ]


def report(rows):
    for label, subset in groups(rows):
        require(len(subset), label)

        def spectra(method):
            e = np.array([[float(r[f'{method}_S{i}_Eh']) for i in (0, 1)] for r in subset])
            return np.column_stack((e, e[:, 1] - e[:, 0]))

        f = spectra('fci')
        ref = np.abs(spectra('xms') - f)
        for method in ['balanced', 'cubic', 'full_cubic', 'xms']:
            error = spectra(method) - f
            p = dict(sample=label, count=len(error), method=method)
            for j, key in enumerate(['S0', 'S1', 'gap']):
                v = np.abs(error[:, j])
                p[key + '_MAE_mEh'] = 1000 * v.mean()
                p[key + '_wins'] = int((v < ref[:, j] - 1.0e-9).sum())
                p[key + '_ties'] = int((np.abs(v - ref[:, j]) <= 1.0e-9).sum())
            v = error[:, 2] * 1000
            p.update(
                gap_RMSE_mEh=np.sqrt(np.mean(v * v)),
                gap_max_mEh=np.abs(v).max(),
                worst=subset[np.argmax(np.abs(v))]['key'],
            )
            print(label, method, *(round(p[k + '_MAE_mEh'], 4) for k in ('S0', 'S1', 'gap')), p['gap_wins'])
            yield p


def write(path, rows):
    with path.open('x', newline='') as fp:
        w = csv.DictWriter(fp, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--transfer', type=Path)
    parser.add_argument('--supplemental', type=Path)
    a = parser.parse_args()
    a.out.mkdir()
    rows = [point(*args) for args in read_inputs(a.root, a.transfer, a.supplemental)]
    write(a.out / 'points.csv', rows)
    write(a.out / 'metrics.csv', list(report(rows)))
