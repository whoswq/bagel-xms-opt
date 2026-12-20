"""Evaluate projected SA orbital curvatures and directly re-solve independent CI displacements."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from singlet import Singlet
from curvature import Endpoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('table',type=Path)
    p.add_argument('projection',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('labels',nargs='*',default=['cpu-A','cpu-D','cpu-C','gpu-D','gpu-A','cpu-B','gpu-B','gpu-C'])
    args=p.parse_args()
    args.output.mkdir(exist_ok=True)
    start=time.monotonic()
    ci=Singlet(args.table)
    for key in args.labels:
        path=args.output/(key+'.json')
        if path.exists():
            print('exists',path)
            continue
        with np.load(args.projection/(key+'.npz')) as archive:
            obj=Endpoint(archive,ci)
            print(key,'replay',obj.trace,flush=True)
            result=obj.diagonalize()
            print(key,'lowest',result['relaxed_lowest'],'fixed',result['fixed_lowest'],'grad',result['grad_norm'],flush=True)
            np.savez(args.output/(key+'.npz'),eig=obj.eig,grad=obj.grad,
                     modes=obj.vectors[:,:12],fixed=obj.fixed,relaxed=obj.relaxed,
                     p=obj.p,q=obj.q,coeff=archive['coeff'],nc=obj.nc,nv=obj.nv)
            result['tests']=[obj.test()]
            print(key,'finite curvature',result['tests'][0],flush=True)
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
            tmp.replace(path)
            print(key,'time',time.monotonic()-start,flush=True)


if __name__=='__main__':
    main()
