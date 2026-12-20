#!/usr/bin/env python3
"""Follow the third singlet on the stored SA2 paths, without changing their orbitals."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from time import monotonic

import numpy as np

CAS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CAS/'abcd'), str(CAS/'stability')]
from overlap import Snapshot, array, inner, occupations
from singlet import Singlet


def roots(l, h, solver, coeff):
    # Only excitation energies are needed. Contract the active rows and
    # the closed projector, omitting the common scalar closed-shell energy.
    core, active = coeff[:,:84], coeff[:,84:]
    n,q = l.shape[0],l.shape[-1]
    half = (active.T @ l.reshape(n,n*q)).reshape(8,n,q)
    rho = (core@core.T).ravel() @ l.reshape(n*n,q)
    ac = (core.T@half).reshape(8,-1)
    aa = (active.T@half).reshape(64,q)
    f = active.T@h@active+2*(aa@rho).reshape(8,8)-ac@ac.T
    v = (aa@aa.T).reshape(8,8,8,8)
    w,z,_,res = solver.solve(f, v)
    return w, (solver.p.T@z).T.reshape(3,70,70), float(np.max(res))


def scan(directory, u, l, h, solver):
    log = (directory/'run.log').read_text()
    folder = directory/'snapshots'
    bits = tuple(occupations(folder/f'{s}.txt',8) for s in ('alpha','beta'))
    records = [(int(k),float(v)) for k,v in re.findall(r'ABCD_MACRO iter=(\d+) .+? gap=(\S+)',log)]
    if 'ABCD_FINAL ' not in log or 'ABCD_REJECT ' in log or 'EXCEPTION RAISED' in log:
        raise ValueError('Expected a converged, rejection-free trajectory')
    prev = None
    result = []
    t = monotonic()
    for k,gap in records:
        coeff = array(folder/f'{k}.mo',(778,92))
        ci = array(folder/f'{k}.ci',(2,70,70),order='C')
        w,det,res = roots(l,h,solver,coeff)
        delta = float(w[1]-w[0]-gap)
        cross = np.abs(ci.reshape(2,-1)@det.reshape(3,-1).T)
        if abs(delta)>1.e-8 or min(np.diag(cross))<.9999:
            raise ValueError(f'CI replay mismatch at {k} {cross} {delta}')
        point = Snapshot(u@coeff,det,bits).normalized(84)
        row = dict(macro=k,gap10=float(w[1]-w[0]),gap21=float(w[2]-w[1]),
                   error10=delta,residual=res,archived_diagonal=np.diag(cross).tolist())
        if prev is not None:
            overlap = inner(prev,point,84)[1:,1:]
            row.update(S12_abs=np.abs(overlap).tolist(),
                       S12_singular=np.linalg.svd(overlap,compute_uv=False).tolist(),
                       swap=bool(np.linalg.norm(np.diag(overlap[:,::-1]))>np.linalg.norm(np.diag(overlap))))
        prev = point
        result.append(row)
        if k%10==0:
            print(directory.name,k,row['gap21'],monotonic()-t,file=sys.stderr,flush=True)
    return dict(steps=result,closest=min(result,key=lambda v:v['gap21'])['macro'],
                min_gap21=min(v['gap21'] for v in result),max_error10=max(abs(v['error10']) for v in result),
                min_match=min(min(v['archived_diagonal']) for v in result),
                swaps=[v['macro'] for v in result if v.get('swap')])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('common','table','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('runs',nargs='+',type=Path)
    args=parser.parse_args()
    l=np.memmap(args.common/'L.bin',dtype='<f8',shape=(778,778,2876),mode='r')
    sha=hashlib.sha256(l).hexdigest()
    ref=json.loads((CAS/'abcd/results.json').read_text())['runs']['cpu-D']
    solver=Singlet(args.table)
    if sha!=ref['l_digest'] or solver.sha256!=ref['csf_sha256']:
        raise ValueError('Unexpected CPU spectral integrals or CI table')
    h=array(args.common/'H.bin',(778,778))
    u=np.linalg.cholesky(array(args.common/'S.bin',(778,778))).T
    out=dict(L_sha256=sha,csf_sha256=solver.sha256,runs={})
    for path in args.runs:
        out['runs'][path.name]=scan(path,u,l,h,solver)
        tmp=args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
        tmp.replace(args.output)
