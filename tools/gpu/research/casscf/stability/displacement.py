"""Independent D-branch check of the endpoint displacement and mode projection."""
import argparse
import json
from pathlib import Path
import numpy as np
import scipy.linalg as la


def check(directory,study):
    s=np.fromfile(study/'rhf/overlap.bin',dtype='<f8').reshape(778,778)
    a=np.load(directory/'refined/cpu-D.npz')
    b=np.load(directory/'full/gpu-D.npz')
    cpu,gpu=a['coeff'],b['coeff']
    if not np.array_equal(a['p'],b['p']) or not np.array_equal(a['q'],b['q']):
        raise ValueError('Inconsistent rotation coordinates')
    op=json.loads((directory/'validation/cpu-D.json').read_text())
    def slope(sample):
        return (sample['plus']['gap01']-sample['minus']['gap01'])/(2*sample['h'])
    gap_slope=(4*slope(op['samples'][-1])-slope(op['samples'][-2]))/3
    def tangent(cross):
        rotations=la.block_diag(*(la.polar(cross[section,section])[0]
             for section in (slice(84),slice(84,92),slice(92,None))))
        aligned=cross@rotations.T
        k=.5*(aligned-aligned.T)
        y=k[a['p'],a['q']]
        t=float(y@a['mode'])
        return y,dict(norm=float(la.norm(y)),mode_projection=t,fraction=t*t/float(y@y),
                      linear_gap_along_mode=t*gap_slope,linear_SA=float(y@a['gradient']),
                      defect=float(la.norm(aligned.T@aligned-np.eye(778))))
    y,raw=tangent(cpu.T@s@gpu)
    # Preserve the nested spans (closed, then active, then complete).
    # Reorthogonalize the two full frames before taking their overlap,
    # reducing metric cancellation in diffuse virtual orbitals.
    u=la.cholesky(s)
    def ortho(z):
        q,r=la.qr(u@z)
        return q*np.sign(r.diagonal())[None,:]
    z,verified=tangent(ortho(cpu).T@ortho(gpu))
    return dict(raw=raw,qr=verified,tangent_difference=float(la.norm(z-y)),gap_slope=gap_slope)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    ap.add_argument('study',type=Path)
    args=ap.parse_args()
    print(json.dumps(check(args.directory,args.study),indent=2,allow_nan=False))
