"""Cubic adjoints vs displacements, FCI and XMS for the ten archived bond directions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
TABLE = BASE / 'fci_set'
sys.path[:0] = [str(BASE), str(TABLE / 'derivatives')]
from evaluate import local, graph_link
from cubic import Cubic
from pyscf import gto
from verify import require, state_check


def compute(row, job, root, displaced_root):
    key = row['key']
    folder = displaced_root / key
    with np.load(root / key / 'input.npz') as z:
        data = dict(z)
    (_, ref, _, _, _), _ = local(data, job)
    model, bag = Cubic(ref.data), Cubic(data)
    audit = state_check(model.energies, bag.energies)
    result = model.response(ref)
    analytic = np.r_[result['gradients'][:, -1, 2], result['nac'][0, 1, -1, 2]]
    fci = np.array(row['finite']['fci']['richardson'])
    levels, refined = [], []
    # Independently optimized BAGEL orbitals and CI at all displacements.
    for step in (1000, 500):
        energies, links, opt, ov = [], [], [], []
        for sign in ('plus', 'minus'):
            path = folder / (sign + str(step))
            with np.load(path / 'input.npz') as z:
                delta = dict(z)
                displaced = Cubic(delta, plan=bag.plan)
            info = json.loads((path / 'reference.json').read_text())
            (_, r, _, _, _), _ = local(delta, info)
            cross = ref.mo.T @ gto.intor_cross('int1e_ovlp', ref.mol, r.mol) @ r.mo
            y = Cubic(r.data, plan=model.plan)
            state_check(y.energies, displaced.energies)
            opt.append(y.energies)
            ov.append(graph_link(model, y, cross))
            energies.append(displaced.energies)
            links.append(graph_link(bag, displaced, np.load(path / 'mo_overlap.npy')))
        ds = np.subtract(*links) / (2 * step * 1.0e-6)
        levels.append(np.r_[np.subtract(*energies) / (2 * step * 1.0e-6), (ds[0, 1] - ds[1, 0]) / 2])
        ds = np.subtract(*ov) / (2 * step * 1.0e-6)
        refined.append(np.r_[np.subtract(*opt) / (2 * step * 1.0e-6), (ds[0, 1] - ds[1, 0]) / 2])
    independent = (4 * refined[1] - refined[0]) / 3 - analytic
    require(np.max(abs(independent)) < 1.0e-8, (key, independent))
    extrapolated = (4 * levels[1] - levels[0]) / 3
    err = extrapolated - analytic
    err[2] = abs(extrapolated[2]) - abs(analytic[2])
    require(np.max(abs(err)) < 1.0e-6, (key, err))
    errors = dict(row['errors'], cubic=analytic - fci)
    errors['cubic'][2] = abs(analytic[2]) - abs(fci[2])
    return dict(
        key=key,
        audit=audit,
        analytic=analytic,
        fci=fci,
        errors=errors,
        fd=levels,
        extrapolated=extrapolated,
        fd_error=err,
        refined=refined,
        refined_error=independent,
        z_residual=max(r['residual'] for r in result['info']['solves']),
    )


def run(root, lih=None, h4=None):
    jobs = {r['key']: r['job'] for r in json.loads((TABLE / 'raw.json').read_text())['points']}
    points = []
    for filename, displacements in [('raw', lih or root / 'diff'), ('h4', h4 or root / 'diff4')]:
        for row in json.loads((TABLE / 'derivatives' / (filename + '.json')).read_text())['points']:
            pt = compute(row, jobs[row['key']], root, displacements)
            print(pt['key'], pt['fd_error'], flush=True)
            points.append(pt)
    require(len(points) == 10, 'incomplete derivative scan')
    errs = {k: np.abs([p['errors'][k] for p in points]) for k in ('balanced', 'cubic', 'xms')}
    result = dict(
        components=['g0', 'g1', 'abs_nac'],
        units=['Eh/bohr', 'Eh/bohr', '1/bohr'],
        mae={k: v.mean(axis=0) for k, v in errs.items()},
        wins={k: (v < errs['xms']).sum(axis=0) for k, v in errs.items()},
        max_refined_error=np.abs([p['refined_error'] for p in points]).max(axis=0),
        max_fd_error=np.abs([p['fd_error'] for p in points]).max(axis=0),
    )
    print(result)
    return dict(**result, points=points)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--lih', type=Path)
    p.add_argument('--h4', type=Path)
    args = p.parse_args()
    report = run(args.root, args.lih, args.h4)
    with args.out.open('x') as f:
        print(json.dumps(report, indent=2, default=lambda x: x.tolist(), allow_nan=False), file=f)
