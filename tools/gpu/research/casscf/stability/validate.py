"""Transport low modes by D2, evaluate full residuals and check displaced energies."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import scipy.linalg as la
from full import OrbitalHessian, Singlet, n,q,nc,na,no,a
from symmetry import representation


def rotations(obj,reference,metric,transforms):
    c=reference['coeff']
    maps={name:obj.c.T@metric@(op@c) for name,op in transforms.items()}
    def score(u):
        return la.norm(u[:nc,:nc])**2+la.norm(u[a,a])**2
    name=max(maps,key=lambda key:score(maps[key]))
    cross=maps[name]
    gauges=[la.polar(cross[b,b])[0] for b in (slice(0,nc),a,slice(no,None))]
    u=la.block_diag(*gauges)
    if la.norm(cross-u)>.001:
        raise ValueError('No matching orientation for this branch')
    # Coordinates rotate independently in the three orbital subspaces.
    original=np.zeros((n,n))
    original[reference['p'],reference['q']]=reference['mode']
    transformed=u@(original-original.T)@u.T
    y=transformed[obj.p,obj.r]
    return name,y/la.norm(y),float(la.norm(cross-u))


def gap_shift(obj,solver,next_frame,metric):
    # Remove rotations within closed/active/virtual spaces. For very nearby
    # endpoints the skew part gives the tangent up to cubic terms.
    cross=obj.c.T@metric@next_frame
    gauges=[la.polar(cross[b,b])[0] for b in (slice(0,nc),a,slice(no,None))]
    aligned=cross@la.block_diag(*gauges).T
    k=.5*(aligned-aligned.T)
    y=k[obj.p,obj.r]
    dh=obj.act.T@y[obj.cy]
    dh[:36]+=obj.cl.T@y[obj.cx]
    dH=(solver.map.T@dh).reshape(solver.n,solver.n)
    de=np.diag(obj.states.T@dH@obj.states)
    return dict(rotation_norm=float(la.norm(y)), gap_first_order=float(de[1]-de[0]),
                SA_first_order=float(y@obj.grad),orthogonality=float(la.norm(aligned.T@aligned-np.eye(n))))


def reduced_generator(obj,y):
    # K has no virtual-virtual block. The occupied orbitals together
    # with the column space of K_vo form an invariant subspace, so exponentiate
    # there without any angular truncation or small-angle approximation.
    no=obj.space[2]
    k=obj.matrix(y)
    uv,r=la.qr(k[no:,:no],mode='economic')
    basis=la.block_diag(np.eye(no),uv)
    kr=basis.T@k@basis
    if la.norm(k-basis@kr@basis.T)>1.e-10:
        raise ValueError('Generator projection defect')
    x=obj.c@basis
    mo=x.T@obj.h@x
    ell=np.empty((2*no,2*no,q))
    ell[:no,:no]=obj.half[:no]
    ell[no:,:no]=(uv.T@obj.half[no:].reshape(n-no,-1)).reshape(no,no,q)
    ell[:no,no:]=ell[no:,:no].transpose(1,0,2)
    virtual=x[:,no:]
    tmp=(virtual.T@obj.l).reshape(no,n,q)
    ell[no:,no:]=virtual.T@tmp
    return kr,mo,ell


def displaced(obj,solver,kr,mo,ell,theta):
    u=la.expm(theta*kr)[:,:no]
    h=u.T@mo@u
    tmp=(u.T@ell.reshape(2*no,-1)).reshape(no,2*no,q)
    m=u.T@tmp
    rho=np.einsum('iiP->P',m[:nc,:nc])
    enuc=np.fromfile('enuc.bin')[0]
    core=enuc+2*np.trace(h[:nc,:nc])+2*rho@rho-np.einsum('ijP,ijP->',m[:nc,:nc],m[:nc,:nc])
    ac=m[a,:nc].reshape(na,-1)
    aa=m[a,a].reshape(na*na,-1)
    he=h[a,a]+2*(aa@rho).reshape(na,na)-ac@ac.T
    ve=(aa@aa.T).reshape(na,na,na,na)
    w,c,ham,res=solver.solve(he,ve)
    delta=core-obj.inactive
    return dict(fixed=float(delta+.5*np.trace(obj.states.T@(ham-obj.ham)@obj.states)),
                relaxed=float(delta+.5*sum(w[:2]-obj.values[:2])),residual=float(max(res)),
                min_ci_projection=float(min(abs(np.diag(c[:,:2].T@obj.states)))),
                gap01=float(w[1]-w[0]),gap12=float(w[2]-w[1]))


def test(obj,solver,y,ray):
    kr,mo,ell=reduced_generator(obj,y)
    zero=displaced(obj,solver,kr,mo,ell,0.)
    # A redundant active-active rotation probes the noise floor of a
    # complete CI re-solve. The fixed-coefficient value need not be zero.
    gauge=np.zeros_like(kr)
    gauge[nc,nc+1],gauge[nc+1,nc]=-1.,1.
    null=displaced(obj,solver,gauge,mo,ell,.01)
    samples=[]
    for h in (.02,.01,.005):
        minus=displaced(obj,solver,kr,mo,ell,-h)
        plus=displaced(obj,solver,kr,mo,ell,h)
        row=dict(h=h,minus=minus,plus=plus)
        for key in ('fixed','relaxed'):
            row[key+'_curvature']=(plus[key]+minus[key]-2*zero[key])/h**2
            row[key+'_slope']=(plus[key]-minus[key])/(2*h)
        samples.append(row)
    slope=float(y@obj.grad)
    newton=None
    if ray>0 and slope*slope/(2*ray)>1.e-11:
        step=-slope/ray
        trial=displaced(obj,solver,kr,mo,ell,step)
        newton=dict(angle=step,predicted=.5*step*slope,actual=trial['relaxed']-zero['relaxed'],
                    gap_change=trial['gap01']-zero['gap01'],trial=trial)
    return dict(zero=zero,gauge=null,samples=samples,newton=newton)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('table',type=Path)
    ap.add_argument('projection',type=Path)
    ap.add_argument('survey',type=Path)
    ap.add_argument('refined',type=Path)
    ap.add_argument('study',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('labels',nargs='+')
    args=ap.parse_args()
    args.output.mkdir(exist_ok=True)
    solver=Singlet(args.table)
    s=np.fromfile('S.bin').reshape(n,n)
    h=np.fromfile('H.bin').reshape(n,n)
    g=json.loads((args.study/'cpu/A/input.json').read_text())['bagel'][0]['geometry']
    transforms,_=representation(g,s,h)
    large=np.memmap('L.bin',dtype='<f8',shape=(n,n,q),mode='r')
    start=time.monotonic()
    for key in args.labels:
        dest=args.output/(key+'.json')
        if dest.exists():
            continue
        ref='cpu-C' if key in ('cpu-A','cpu-C') else 'cpu-D'
        with np.load(args.projection/(key+'.npz')) as archive, np.load(args.refined/(ref+'.npz')) as mode:
            obj=OrbitalHessian(archive,solver,large)
            name,y,diff=rotations(obj,mode,s,transforms)
            hy=obj.apply(y)
            ray=float(y@hy)
            data=dict(reference=ref,rotation=name,alignment=diff,replay=obj.replay,
                      relaxed=ray,fixed=float(ray+y@obj.correction(y)),gradient=float(y@obj.grad),
                      residual=float(la.norm(hy-y*ray)),norm2_CA_CV_AV=[
                        float(la.norm(y[mask])**2) for mask in (obj.p<no,(obj.p>=no)&(obj.r<nc),obj.r>=nc)])
            with np.load(args.survey/(key+'.npz')) as own:
                data['independent_mode_overlap']=float(abs(own['mode']@y))
            if key=='cpu-D':
                with np.load(args.survey/'gpu-D.npz') as nxt:
                    data['towards_gpu_D']=gap_shift(obj,solver,nxt['coeff'],s)
            print('mode',key,ray,data['residual'],time.monotonic()-start,flush=True)
            data.update(test(obj,solver,y,ray))
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
            tmp.replace(dest)
            print(key,'fd',[(r['fixed_curvature'],r['relaxed_curvature']) for r in data['samples']],
                  's',time.monotonic()-start,flush=True)
            del obj


if __name__=='__main__':
    main()
