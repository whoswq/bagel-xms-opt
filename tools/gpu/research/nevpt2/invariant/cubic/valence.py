"""Post hoc SA2(6,6) control for the two scans where XMS won every original gap."""
import argparse
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / 'fci_set'), str(BASE)]
import prepare
import solve
import numpy as np
from benchmark import parse_smith, save, require
from cubic.panel import point
from verify import state_check


def reference(build, folder, key, species, radius, nact):
    folder.mkdir()
    job = prepare.input_job(species, radius)
    cas = job['bagel'][2]
    cas.update(nclosed=cas['nclosed'] - 1, nact=nact)
    save(folder / 'reference.json', job)
    row = dict(key=key, job=job, failures={})
    try:
        log, _ = prepare.execute(folder, 'reference', build / 'BAGEL', 'reference.json')
        require('MKL ERROR' not in log, 'empty or invalid reference operation')
        row['reference'] = prepare.reference_check(log, cas, active_e=6)
        log, _ = prepare.execute(folder, 'export', build / 'xms_probe', 'ref', 'export')
        row['reference'].update(prepare.integrals(folder, log, cas, active_e=6))
        save(folder / 'xms.json', prepare.xms_job(0.2))
        log, _ = prepare.execute(folder, 'xms', build / 'xms_probe', 'ref', 'xms.json')
        require('MKL ERROR' not in log, 'empty or invalid XMS operation')
        row['xms'] = parse_smith(log)
        row['xms'].pop('seconds')
    except (ValueError, RuntimeError, IndexError) as exc:
        row['failures']['BAGEL'] = prepare.reason(folder, exc)
    save(folder / 'metadata.json', row)
    print(key, row['failures'] or 'reference and XMS converged', flush=True)


def evaluate(folder, original):
    row = json.loads((folder / 'metadata.json').read_text())
    if not row['failures']:
        with np.load(folder / 'input.npz') as z:
            data = dict(z)
        solve.compare_ci(data, row)
        row['spectrum_check'] = state_check(
            np.array(row['fci']['energies_Eh']), np.array(original['fci']['energies_Eh'])
        )
        for method in ('balanced', 'full'):
            row[method] = solve.run_model(data, *solve.OPTIONS[method])
        row['cubic_check'] = point('valence', row, data)
        print(row['key'], row['model_check']['status'], flush=True)
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('build', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--nh3-five', action='store_true', help='leave one virtual orbital in STO-3G ammonia')
    p.add_argument('--reuse', action='store_true', help='read previously prepared BAGEL references')
    args = p.parse_args()
    out = args.out.resolve()
    names = ('NH3',) if args.nh3_five else ('H6', 'NH3')
    cases = [(*c, 5 if args.nh3_five else 6) for c in prepare.plan() if c[1] in names]
    if not args.reuse:
        out.mkdir()
        save(out / 'plan.json', cases)
        for c in cases:
            reference(args.build.resolve(), out / c[0], *c)
    old = json.loads((BASE / 'fci_set/raw.json').read_text())
    lookup = {row['key']: row for row in old['points']}
    result = dict(
        order='balanced',
        s=100.0,
        eta=1.0e-6,
        xms=prepare.xms_job(0.2),
        points=[evaluate(out / key, lookup[key]) for key, *_ in cases],
    )
    save(out / 'valence.json', result)
