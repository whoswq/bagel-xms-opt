#!/usr/bin/env python3
"""Restart the capped 81/113 trajectory from its last evaluated MO frame."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import scipy.linalg as la

CAS = Path(__file__).resolve().parents[2]


def generate(run, reference, common, output):
    data = json.loads((reference/'input.json').read_text())
    last = json.loads((run/'input.json').read_text())['bagel'][-1]
    if last['active']!=[80,81,86,87,88,104,109,111,112,113]:
        raise ValueError('Unexpected 81/113 expansion')
    cas = data['bagel'][-1]
    if (last['thresh'],last['nstate'],last['nclosed'])!=(cas['thresh'],3,83):
        raise ValueError('Changed convergence conditions')
    tensor = common/'L.bin'
    expected = json.loads((CAS/'abcd/results.json').read_text())['runs']['cpu-D']['l_digest']
    if str(tensor.resolve())!=cas['common_df'] or hashlib.sha256(np.memmap(tensor,dtype='u1',mode='r')).hexdigest()!=expected:
        raise ValueError('Incorrect common CPU D spectral tensor')
    log = (run/'run.log').read_text()
    if 'Max iteration reached during the second-order optimization' not in log:
        raise ValueError('Expected a capped trajectory')
    k = last['maxiter']-1
    row, = re.findall(rf'^ABCD_MACRO iter={k} (.+)$',log,re.M)
    energies = [float(x) for x in re.findall(r'energy[012]=(\S+)',row)]
    if len(energies)!=3 or f'ABCD_REJECT iter={k} ' in log:
        raise ValueError('Incorrect snapshot index')
    no = last['nclosed'] + last['nact']
    snap = run/'snapshots'/f'{k}.mo'
    x = np.fromfile(snap,'<f8').reshape(778,no,order='F')
    u = la.cholesky(np.fromfile(common/'S.bin','<f8').reshape(778,778))
    q,_ = la.qr(u@x,mode='full')
    frame = np.column_stack((x,la.solve_triangular(u,q[:,no:])))
    if la.norm((u@frame).T@(u@frame)-np.eye(778))/778 > 1.e-10:
        raise ValueError('Loss of orthogonality')
    output.mkdir()
    path = output/'seed.bin'
    frame.T.copy().tofile(path)
    if not path.read_bytes().startswith(snap.read_bytes()):
        raise ValueError('Occupied frame changed')
    cas.update(nact=last['nact'],nclosed=last['nclosed'],active=list(range(last['nclosed']+1,no+1)),
               csf_table=last['csf_table'], abcd_mo=str(path.resolve()),
               abcd_energy=sum(energies)/len(energies))
    (output/'input.json').write_text(json.dumps(data,indent=2))
    print('Common tensor',expected,'start',k,'energies',energies)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run','reference','common','output'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    generate(args.run,args.reference,args.common,args.output)
