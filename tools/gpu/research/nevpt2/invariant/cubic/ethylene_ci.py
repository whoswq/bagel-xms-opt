"""Refit the ethylene angular crossing with the cubic correction and common DF references."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
CUT = BASE / 'xms/intersections'
sys.path[:0] = [str(BASE), str(CUT)]
import compare as c
from locate import fit
from cubic import Cubic
from verify import require, state_check


def run(build, probe, out, resume=False):
    plan = center = None
    samples = []

    def gap(q, full=False):
        nonlocal plan, center
        folder = out / f'point-{len(samples):02d}'
        saved = folder / 'point.json'
        if resume and saved.exists():
            record = json.loads(saved.read_text())
            require(np.linalg.norm(q - record['q_rad']) < 1.0e-12, 'incompatible checkpoint')
            require(not full or 'full_cubic' in record['energies_Eh'], 'missing uncontracted check')
            if center is None:
                job = json.loads((folder / 'reference.json').read_text())
                center = c.reconstruct(folder, job['bagel'][2])[0]['ci']
            samples.append(record)
            return record['gaps_Eh']['cubic']
        folder.mkdir()
        c.inputs('ethylene', folder, q)
        job = json.loads((folder / 'reference.json').read_text())
        log = c.execute(folder, 'reference', build / 'BAGEL', 'reference.json')
        diag = c.convergence(log, 3)
        c.execute(folder, 'export', probe, 'ref', 'export')
        data, cas, tests = c.reconstruct(folder, job['bagel'][2])
        if center is None:
            center = data['ci']
        else:
            c.execute(folder, 'overlap', build / 'overlap', out / 'point-00/ref', 'ref')
            tests['overlap'] = c.overlaps(folder, center, data)
        xms, diag['xms'] = c.xms(c.execute(folder, 'xms', probe, 'ref', 'smith.json'), 3)
        x = Cubic(data, plan=plan, max_mib=6144)
        plan = x.plan
        diag['cas_residual_Eh'] = x.residual
        values = dict(casscf=cas, xms=xms, balanced=np.linalg.eigvalsh(x.second), cubic=x.energies)
        check = c.accelerated.solve(**data, order='balanced', eta=1.0e-6, device='cpu', s=100.0)
        tests['second'] = state_check(values['balanced'], check['energies'])
        if full:
            values['full_cubic'] = Cubic(data, plan=plan, order=0, max_mib=6144).energies
        require(min(e[2] - e[1] for e in values.values()) > 0.05, 'third state too close')
        gaps = {k: float(e[1] - e[0]) for k, e in values.items()}
        record = dict(q_rad=q, diagnostics=diag, tests=tests, energies_Eh=values, gaps_Eh=gaps)
        samples.append(record)
        (folder / 'point.json').write_text(dump(record))
        print(q, gaps, flush=True)
        return gaps['cubic']

    steps = np.asarray(list(c.STEPS.values())) / 0.01
    q = np.zeros(2)
    history = []
    for h in (0.01, 0.001, 0.00005, 0.00005, 0.00005):
        # A small mesh does not guarantee a local fit if the vertex lies far outside it.
        offsets = steps * h
        dq, axes, info = fit(offsets, [gap(q + v, len(history) == 3 and not v.any()) for v in offsets], h)
        history.append(dict(origin_rad=q, halfwidth_rad=h, **info))
        q = q + dq
        if h <= 0.00005 and np.linalg.norm(dq) < h:
            break
    require(gap(q, True) < 1.0e-8, 'recenter the angular grid')
    final = samples[-1]
    rays = []
    for axis, slope in zip(axes, info['slopes']):
        for r in (0.001, 0.0005):
            slopes = np.array([gap(q + sign * r * axis) / r for sign in (1, -1)])
            rays.append(dict(axis=axis, radius_rad=r, slopes=slopes, relerr=slopes / slope - 1))
    comparisons = {}
    for tag in ('balanced', 'xms'):
        point = json.loads((CUT / ('ethylene_' + tag + '.json')).read_text())
        q0 = np.asarray(point['offset'])
        gap(q0)
        for method in ('balanced', 'xms', 'casscf'):
            state_check(samples[-1]['energies_Eh'][method], point['final']['energies_Eh'][method])
        comparisons[tag] = dict(distance_rad=np.linalg.norm(q - q0), gaps_Eh=samples[-1]['gaps_Eh'])
    return dict(
        fits=history,
        offset_rad=q,
        slopes=info['slopes'],
        rays=rays,
        gaps_Eh=final['gaps_Eh'],
        comparisons=comparisons,
        samples=samples,
    )


def dump(record):
    return json.dumps(record, allow_nan=False, default=lambda x: x.tolist(), indent=2) + '\n'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('build', 'probe', 'out'):
        p.add_argument(k, type=lambda s: Path(s).resolve())
    p.add_argument('--resume', action='store_true', help='reuse completed points of this same run')
    a = p.parse_args()
    a.out.mkdir(exist_ok=a.resume)
    require(not (a.out / 'ethylene.json').exists(), 'already finished')
    result = run(a.build, a.probe, a.out, a.resume)
    (a.out / 'ethylene.json').write_text(dump(result))
