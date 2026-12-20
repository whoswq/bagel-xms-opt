"""Map TPE endpoint wavefunctions by its geometry-preserving D2 rotations."""
import argparse
from collections import deque
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'abcd'))
from overlap import Snapshot, Trajectory, array, compare


def representation(geometry,metric,hcore):
    coords=np.array([a['xyz'] for a in geometry])
    elements=np.array([a['atom'] for a in geometry])
    # TPE aug-cc-pVDZ, spherical AOs in BAGEL atom-major shell order.
    ptr=np.cumsum([0]+[{'C':23,'H':9}[x] for x in elements])
    if ptr[-1]!=len(metric):
        raise ValueError('Wrong AO dimension')
    gram=coords.T@coords
    if np.max(abs(coords.mean(axis=0)))>1.e-12 or np.max(abs(gram-np.diag(np.diag(gram))))>1.e-10:
        raise ValueError('Coordinate axes must be centered and principal')
    if min(np.diff(np.sort(np.diag(gram))))<1.e-5:
        raise ValueError('Degenerate principal axes')
    transforms,checks={},{}
    for signs in itertools.product([1,-1],repeat=3):
        delta=cdist(coords*np.array(signs),coords)
        targets=delta.argmin(axis=1)
        if np.max(delta.min(axis=1))>1.e-12 or not np.array_equal(elements[targets],elements):
            continue
        if np.prod(signs)<0:
            raise ValueError('Unexpected improper operation')
        name='I' if all(x==1 for x in signs) else 'C2'+'xyz'[signs.index(1)]
        # A 180-degree rotation about a coordinate axis acts diagonally on
        # real spherical components. Derive signs from overlap edges without
        # assuming any particular ordering inside the spherical shells.
        perm=np.concatenate([np.arange(ptr[i],ptr[i+1]) for i in targets])
        rotated=metric[perm][:,perm]
        phase=np.zeros(len(metric),dtype=int)
        phase[0]=1
        queue=deque([0])
        while queue:
            i=queue.popleft()
            new=np.flatnonzero((phase==0)&(abs(metric[i])>1.e-4))
            phase[new]=phase[i]*np.sign(metric[i,new]*rotated[i,new])
            queue.extend(new)
        if 0 in phase or not np.array_equal(phase[perm],phase):
            raise ValueError('Incomplete AO component signs')
        for element in set(elements):
            if len({tuple(phase[ptr[i]:ptr[i+1]]) for i in np.where(elements==element)[0]})!=1:
                raise ValueError('Inconsistent atom-local phases')
        product=phase[:,None]*phase
        ds=rotated*product-metric
        dh=hcore[perm][:,perm]*product-hcore
        checks[name]=dict(signs=signs,atom_map=targets.tolist(),S_max=float(abs(ds).max()),
                          H_max=float(abs(dh).max()),S_rel=float(np.linalg.norm(ds)/np.linalg.norm(metric)),
                          H_rel=float(np.linalg.norm(dh)/np.linalg.norm(hcore)))
        if max(checks[name]['S_rel'],checks[name]['H_rel'])>1.e-12:
            raise ValueError('AO symmetry validation failed')
        transforms[name]=np.eye(len(metric))[perm]*phase[:,None]
    if set(transforms)!={'I','C2x','C2y','C2z'}:
        raise ValueError('D2 group verification failed')
    if not np.array_equal(transforms['C2x']@transforms['C2y'],transforms['C2z']):
        raise ValueError('D2 multiplication verification failed')
    return transforms,checks


def analyze(directory,hpath):
    config=json.loads((directory/'cpu/A/input.json').read_text())['bagel']
    mol,cas=config
    s=array(directory/'rhf/overlap.bin',(778,778))
    u=np.linalg.cholesky(s).T
    transforms,checks=representation(mol['geometry'],s,array(hpath,s.shape))
    files={}
    for side,label in itertools.product(('cpu','gpu'),'ABCD'):
        folder=directory/side/label
        trial=Trajectory(folder,np.eye(len(s)),cas)
        if not trial.final:
            raise ValueError('Missing endpoint '+str(folder))
        coeff=array(folder/'snapshots/final.mo',(778,92))
        ci=array(folder/'snapshots/final.ci',(2,70,70),order='C')
        files[side+'-'+label]={name:Snapshot(u@(op@coeff),ci.copy(),trial.strings).normalized(84)
                               for name,op in transforms.items()}
    results={}
    for left,right in itertools.combinations_with_replacement(files,2):
        matches={name:compare(files[left]['I'],files[right][name],84) for name in transforms}
        best=max(matches,key=lambda k: sum(np.diag(matches[k]['abs_overlap'])**2))
        results[left+'/'+right]=dict(best=best,all=matches)
    return dict(operations=checks,pairs=results)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('H',type=Path)
    args=ap.parse_args()
    print(json.dumps(analyze(args.root,args.H),indent=2,allow_nan=False))
