#!/usr/bin/env python3
"""Evaluate saved TPE endpoints and their displacement from CPU D on one Hamiltonian."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import scipy.linalg as la

STUDY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDY/'stability'), str(STUDY/'abcd')]
from full import OrbitalHessian, Singlet, n, q
from project import read
from summary import difference, energies
from symmetry import representation
from validate import gap_shift, rotations


def archive(folder):
    log = (folder/'run.log').read_text()
    (a, b), = re.findall(r'CAS_FINAL \d+ \S+ (\S+) (\S+)', log)
    if 'Second-order optimization converged.' not in log or 'EXCEPTION RAISED' in log:
        raise ValueError('Missing converged CAS result')
    (x, y), = re.findall(r'ABCD_FINAL .* energy0=(\S+) energy1=(\S+)', log)
    return dict(coeff=read(folder/'snapshots/final.mo', (n,92)),
                ci=read(folder/'snapshots/final.ci', (4900,2)),
                original=np.array([float(a),float(b)]), after_semi=energies(x,y))


def displacement(d, solver, frame, mode, s):
    # Match the endpoint in the AO metric, then remove redundant rotations.
    shift = gap_shift(d, solver, frame, s)
    u = la.cholesky(s)
    def ortho(mo):
        v, r = la.qr(u@mo)
        return v*np.sign(r.diagonal())[None,:]
    cross = ortho(d.c).T @ ortho(frame)
    align = la.block_diag(*(la.polar(cross[b,b])[0] for b in (slice(84),slice(84,92),slice(92,None))))
    cross = cross @ align.T
    y = (.5*(cross-cross.T))[d.p,d.r]
    shift['soft_fraction'] = float((y@mode['mode'])**2/(y@y))
    return shift


def run(args):
    paths = {side+'-D': (args.abcd/side/'D').resolve() for side in ('cpu','gpu')}
    paths.update({folder.name: folder.resolve() for folder in args.runs})
    solver = Singlet(args.csf)
    controls = json.loads((STUDY/'abcd/results.json').read_text())['runs']
    if solver.sha256 != controls['cpu-D']['csf_sha256']:
        raise ValueError('Wrong CSF table')
    s = read(args.common/'S.bin', (n,n))
    h = read(args.common/'H.bin', (n,n))
    if not np.array_equal(s, read(args.abcd/'rhf/overlap.bin',(n,n))):
        raise ValueError('Wrong AO metric')
    mol = json.loads((STUDY/'energy_suite.json').read_text())['ta']['input'][0]
    transforms, _ = representation(mol['geometry'],s,h)
    os.chdir(args.common)
    l = np.memmap('L.bin', dtype='<f8', shape=(n,n,q), mode='r')
    digest = hashlib.sha256(l).hexdigest()
    if any(digest != controls[key]['l_digest'] for key in ('cpu-C','cpu-D')):
        raise ValueError('Expected the original CPU spectral DF tensor')
    out = {}
    with np.load('refined/cpu-D.npz') as mode:
        for key, folder in paths.items():
            data = archive(folder)
            if key == 'cpu-D':
                # Use the same closed and virtual gauges as the reference mode.
                with np.load('projection/cpu-D.npz') as ref:
                    d = obj = OrbitalHessian(ref,solver,l)
                if np.max(np.abs(d.c-mode['coeff'])) > 1.e-9:
                    raise ValueError('Wrong D reference frame')
            else:
                obj = OrbitalHessian(data,solver,l)
            name, y, _ = rotations(obj,mode,s,transforms)
            hy = obj.apply(y)
            value = float(y@hy)
            original = energies(*data['original'])
            current = energies(*obj.energy)
            result = dict(original=original, common=current, replay=obj.replay, rotation=name,
                          delta_vs_original=difference(original,current),
                          delta_vs_after_semi=difference(data['after_semi'],current),
                          rayleigh=value, residual=float(la.norm(hy-y*value)))
            if key != 'cpu-D':
                shift = displacement(d,solver,transforms[name]@obj.c,mode,s)
                shift['actual_gap_change'] = current['gap']-out['cpu-D']['common']['gap']
                result['shift_from_cpu_D'] = shift
            out[key] = result
            del obj
    return dict(L_sha256=digest, csf_sha256=solver.sha256, runs=out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('abcd', type=Path)
    p.add_argument('common', type=Path)
    p.add_argument('csf', type=Path)
    p.add_argument('runs', type=Path, nargs='+')
    print(json.dumps(run(p.parse_args()), indent=2, allow_nan=False))
