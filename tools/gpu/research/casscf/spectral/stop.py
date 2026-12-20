#!/usr/bin/env python3
"""Re-evaluate the CPU B stopping gradient with archived and fully re-solved CI vectors."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY/'stability'))
from full import OrbitalHessian, Singlet, mixed_density, n, no, a, q
from project import read


def audit(args):
    ref = json.loads((STUDY/'abcd/results.json').read_text())['runs']['cpu-B']
    l = np.memmap(args.cpu/'cpu-AB.bin', dtype='<f8', shape=(n,n,q), mode='r')
    solver = Singlet(args.table)
    if solver.sha256 != ref['csf_sha256'] or hashlib.sha256(l).hexdigest() != ref['l_digest']:
        raise ValueError('Not the original CPU B calculation')
    folder = args.abcd/'cpu/B/snapshots'
    key = str(ref['converged_at'])
    if (folder/(key+'-audit.mo')).exists():
        key += '-audit'
    coeff = read(folder/(key+'.mo'), (n,no))
    ci = read(folder/(key+'.ci'), (4900,2))
    os.chdir(args.common)
    obj = OrbitalHessian(dict(coeff=coeff,ci=ci,original=[ref['final'][k] for k in ('E0','E1')]),solver,l)
    # Evaluate both gradients at exactly the same MO coefficients.
    saved = solver.p @ ci
    d, g = solver.densities(saved)
    dm = np.eye(no)*2
    dm[a,a] = d
    terms = mixed_density(obj.half[:no], d, g).reshape(no,no*q)
    f = np.zeros((n,n))
    f[:,:no] = obj.c.T @ (obj.h @ coeff @ dm + obj.lo @ terms.T)
    grad = 2*(f[obj.p,obj.r]-f[obj.r,obj.p])
    rms = lambda arr: float(np.linalg.norm(arr)/np.sqrt(len(arr)))
    return dict(snapshot=key, archived_rms=ref['orbital_rms'], saved_ci_rms=rms(grad),
                resolved_ci_rms=rms(obj.grad), gradient_difference_rms=rms(grad-obj.grad),
                ci_change_norm=np.linalg.norm(saved-obj.states*np.sign(np.sum(saved*obj.states,axis=0)),
                                              axis=0).tolist(), residual=obj.replay['CI_residual'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('abcd','common','cpu','table'):
        parser.add_argument(key,type=Path)
    print(json.dumps(audit(parser.parse_args()),indent=2,allow_nan=False))
