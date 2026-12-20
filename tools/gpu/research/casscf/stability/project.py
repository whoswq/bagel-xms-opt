"""Project the common BAGEL DF tensors into a nonredundant trial orbital space."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import time
import numpy as np
import scipy.linalg as la


def read(path, shape):
    a = np.fromfile(path, dtype='<f8').reshape(shape,order='F')
    if not np.isfinite(a).all():
        raise ValueError(f'Nonfinite input: {path}')
    return a


def host_space(root, metric, nc, nv):
    def load(key, k='final'):
        return read(root/key/'snapshots'/f'{k}.mo',(778,92))
    # Compare all final active spaces, including distinct orientations.
    keys = [f'{s}/{l}' for l in 'ACDB' for s in ('cpu','gpu')]
    finals = {k: load(k) for k in keys}
    all_active = np.column_stack([m[:,84:] for m in finals.values()])
    frontier = read(root/'rhf/cpu-high.bin',(778,778))[:,88-24:88+36]
    u = la.cholesky(metric,lower=False)
    for key, coeff in finals.items():
        log = (root/key/'run.log').read_text()
        i = int(re.search(r'CAS_FINAL (\d+)',log)[1])
        rejected = set(map(int,re.findall(r'ABCD_REJECT iter=(\d+)',log)))
        earlier = [j for j in range(i) if j not in rejected]
        near = np.column_stack([load(key,j)[:,84:] for j in earlier[-4:]])
        x = u @ coeff
        if np.max(np.abs(x.T@x-np.eye(92)))>1.e-10:
            raise ValueError('Bad original orthogonality '+key)
        qc,qv = la.qr(x,mode='full')[0][:,:84], la.qr(x,mode='full')[0][:,92:]
        def candidates(q, count):
            blocks = []
            # Reserve space for other endpoints, the most recent four
            # iterates, and projections of the spectral CPU RHF frontier.
            for source,limit in [(all_active,16),(near,6),(frontier,count),(q,count)]:
                left = count-sum(z.shape[1] for z in blocks)
                if not left:
                    break
                basis = q.T @ (u @ source if source is not q else source)
                if blocks:
                    old=np.column_stack(blocks)
                    basis-=old@(old.T@basis)
                a,s,_=la.svd(basis,full_matrices=False)
                blocks.append(a[:,:min(limit,left,int((s>1.e-9).sum()))])
            return la.qr(np.column_stack(blocks),mode='full')[0]
        cr = candidates(qc,nc)
        vr = candidates(qv,nv)
        closed = la.solve_triangular(u,qc@cr)
        virtual = la.solve_triangular(u,qv@vr[:,:nv])
        # Preserve the exact active gauge for CI-vector comparisons.
        full = np.column_stack([closed[:,nc:],closed[:,:nc],coeff[:,84:],virtual])
        orthogonality = np.max(np.abs(full.T@metric@full-np.eye(92+nv)))
        if orthogonality>1.e-10:
            raise ValueError('Projection lost orthogonality '+key)
        ci = read(root/key/'snapshots/final.ci',(4900,2))
        yield key,full,ci,orthogonality


def project(full, L, hcore, enuc, nc):
    f = 84-nc
    n,k = full.shape
    d = k-f
    q = L.shape[-1]
    # The raw file and every projected panel use contiguous Q.
    tmp = (full.T @ L.reshape(n,n*q)).reshape(k,n,q)
    lmo = np.empty((k,k,q))
    for i in range(k):
        lmo[i] = full.T @ tmp[i]
    del tmp
    lmo = (lmo+lmo.swapaxes(0,1))*.5
    h = full.T@hcore@full
    rho = np.einsum('iip->p',lmo[:f,:f])
    frozen_energy = (enuc + 2*np.trace(h[:f,:f]) + 2*rho@rho
                     - np.einsum('ijp,ijp',lmo[:f,:f],lmo[:f,:f]))
    lr = lmo[f:,f:].copy().reshape(d*d,q)
    lx = lmo[f:,:f].copy().reshape(d,f*q)
    reduced_h = h[f:,f:] + 2*(lr@rho).reshape(d,d) - lx@lx.T
    return reduced_h, lr.reshape(d,d,q), frozen_energy


def main(args):
    start = time.monotonic()
    s = read(Path('S.bin'),(778,778))
    h = read(Path('H.bin'),(778,778))
    enuc, = read(Path('enuc.bin'),(1,))
    l = np.memmap('L.bin',dtype='<f8',shape=(778,778,2876),mode='r')
    sha = hashlib.sha256(l).hexdigest()
    for label in 'CD':
        if 'ABCD_WHITE sha256='+sha not in (args.root/'cpu'/label/'run.log').read_text():
            raise ValueError('Spectral L differs from original ABCD fixture')
    if not np.array_equal(s,read(args.root/'rhf/overlap.bin',(778,778))):
        raise ValueError('Inconsistent AO metric')
    print('Verified L',sha,'seconds',time.monotonic()-start,flush=True)
    args.output.mkdir(exist_ok=True)
    for key,full,ci,err in host_space(args.root,s,args.nc,args.nv):
        name = key.replace('/','-')
        end = args.output/(name+'.npz')
        if end.exists():
            raise ValueError('Refusing to overwrite '+str(end))
        rh,rl,e0 = project(full,l,h,enuc,args.nc)
        archive = json.loads((args.root/key/'status.json').read_text())
        tmp = end.with_name(name+'.tmp.npz')
        np.savez(tmp,coeff=full,ci=ci,h=rh,L=rl,frozen=e0,nc=args.nc,nv=args.nv,
                 orthogonality=err, original=archive['before_semi'],input_rms=archive['orbital_rms'],
                 L_sha256=sha, csf_sha256=archive['csf_sha256'])
        tmp.replace(end)
        print(name, 'orthogonality', err, 'seconds',time.monotonic()-start,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--nc',type=int,default=28)
    ap.add_argument('--nv',type=int,default=32)
    main(ap.parse_args())
