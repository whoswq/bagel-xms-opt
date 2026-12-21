#!/usr/bin/env python3
"""Test the common soft directions with each backend's reconstructed ABCD integrals."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY/'stability'))
from full import OrbitalHessian, Singlet, n, q
from symmetry import representation
from validate import rotations


def native(args, side):
    # full.py reads S, H, enuc from the directory of the common model.
    folder = (args.export/side).resolve()
    table = args.table.resolve()
    os.chdir(args.common)
    log = (folder/'run.log').read_text()
    controls = json.loads((STUDY/'abcd/results.json').read_text())['runs']
    for marker in ('NATIVE_EXPORT ok', 'ABCD_INPUT n=778 naux=2876'):
        if marker not in log:
            raise ValueError('Wrong fixture or incomplete export')
    solver = Singlet(table)
    mol = json.loads((STUDY/'diagnostic_inputs.json').read_text())['ta']['input'][0]
    s = np.fromfile('S.bin').reshape(n,n)
    ops, _ = representation(mol['geometry'], s, np.fromfile('H.bin').reshape(n,n))
    results = {}
    for labels in (['AB'] if side=='cpu' else ['AB','CD']):
        path = folder/(side+'-'+labels+('.bin' if side=='cpu' else '.tri'))
        rows = n*n if side=='cpu' else n*(n+1)//2
        if path.stat().st_size != rows*q*8:
            raise ValueError('Invalid DF tensor size')
        data = np.memmap(path, dtype='<f8', mode='r', shape=(rows,q))
        if side == 'cpu':
            large = data.reshape(n,n,q)
        else:
            large = np.empty((n,n,q))
            for i in range(n):
                start = i*(i+1)//2
                large[i,:i+1] = data[start:start+i+1]
                large[:i,i] = data[start:start+i]
        for label in labels:
            key = side+'-'+label
            ref = 'cpu-C' if key=='cpu-A' else 'cpu-D'
            with np.load('projection/'+key+'.npz') as arc, np.load('refined/'+ref+'.npz') as mode:
                obj = OrbitalHessian(arc,solver,large)
                name, y, diff = rotations(obj, mode, s, ops)
                hy = obj.apply(y)
                value = float(y @ hy)
                residual = float(np.linalg.norm(hy-value*y))
                results[key] = dict(ref=ref, operation=name, alignment=diff,
                                    original_rms=controls[key]['orbital_rms'], replay=obj.replay,
                                    gap_change_Eh=float(obj.energy[1]-obj.energy[0]-controls[key]['final']['gap']),
                                    rayleigh=value, residual=residual, directional_gradient=float(y@obj.grad))
                del obj
        del data, large
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('common', type=Path)
    parser.add_argument('export', type=Path)
    parser.add_argument('table', type=Path)
    parser.add_argument('side', choices=['cpu','gpu'])
    args = parser.parse_args()
    print(json.dumps(native(args, args.side), indent=2, allow_nan=False))
