#!/usr/bin/env python3
"""Project actual late SA3 macro displacements on a CI-relaxed low orbital mode."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import scipy.linalg as la


def analyze(run, mode, meta, steps):
    report = json.loads(meta.read_text())
    src = run/'snapshots'
    ref = report['replay']
    start = ref['iteration']
    for name, sha in ref['snapshot_sha256'].items():
        if hashlib.sha256((src/name).read_bytes()).hexdigest() != sha:
            raise ValueError('Unexpected reference MO or CI snapshot')
    d = np.load(mode)
    s = np.fromfile(src/'overlap.bin',dtype='<f8').reshape(778,778)
    dual = d['coeff'].T @ s
    p, q, v, g = (d[k] for k in ('p','q','mode','gradient'))
    last = report['history'][-1]
    if not (last['residual'] < report['tol'] and abs(v @ v - 1) < 1.e-10
            and abs(abs(v @ g)-abs(last['grad'])) < 1.e-10):
        raise ValueError('Incorrect low mode')
    # Orient v so that -v is downhill at the reference geometry.
    v *= np.sign(v @ g)
    log = (run/'run.log').read_text()
    rows = re.findall(r'^ABCD_MACRO iter=(\d+) (.+)$', log, re.M)
    e = {int(k):np.array([float(x) for x in re.findall(r'energy[012]=(\S+)', row)]) for k,row in rows}
    if np.max(abs(e[start]-ref['original'])) > 1.e-10:
        raise ValueError('Reference energy mismatch')
    if not steps:
        if 'Second-order optimization converged.' not in log:
            raise ValueError('Need explicit steps for an unfinished trajectory')
        steps = sorted({start+1, *range(start+10,max(e),10), max(e)})
    block = {'closed_active':p<93, 'closed_virtual':(p>=93)&(q<83), 'active_virtual':q>=83}
    data = dict(reference=start, eigenvalue=last['eig'], slope=float(v @ g),
                weight={k:float(v[b] @ v[b]) for k,b in block.items()}, steps=[])
    for t in steps:
        if t <= start or t not in e or f'ABCD_REJECT iter={t} ' in log:
            raise ValueError(f'Invalid step {t}')
        x = dual @ np.fromfile(src/f'{t}.mo',dtype='<f8').reshape(778,93,order='F')
        # Align the closed and active gauges. These off-diagonal blocks
        # represent a first-order displacement, not the exact matrix logarithm.
        align = la.block_diag(la.polar(x[:83,:83])[0],la.polar(x[83:93,83:])[0])
        u = (x @ align.T)[p,q]
        norm, along = float(la.norm(u)), float(v @ u)
        if not 0. < norm < .1:
            raise ValueError('Outside the small-displacement regime')
        de = e[t]-e[start]
        data['steps'].append(dict(macro=t, norm=norm, along=along, fraction=(along/norm)**2,
                                  delta_E=float(de.mean()), delta_gap21=float(de[2]-de[1])))
    return data


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('run','mode','meta'):
        ap.add_argument(name,type=Path)
    ap.add_argument('--steps',type=int,nargs='+')
    args = ap.parse_args()
    print(json.dumps(analyze(args.run,args.mode,args.meta,args.steps),indent=2,allow_nan=False))
