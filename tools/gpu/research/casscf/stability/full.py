"""Matrix-free nonredundant SA2 orbital Hessian using the complete DF tensor."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import scipy.linalg as la
from singlet import Singlet

nc,na,no,n,q=84,8,92,778,2876
a=slice(nc,no)


def mixed_density(l,d,g):
    # Gamma contracted with its last two occupied MO indices.
    nc=len(l)-len(d)
    a=slice(nc,len(l))
    rho_c=np.einsum('iiP->P',l[:nc,:nc])
    rho_a=np.einsum('ijP,ij->P',l[a,a],d)
    value=np.empty_like(l)
    value[:nc,:nc]=-2*l[:nc,:nc]
    i=np.arange(nc)
    value[i,i]+=4*rho_c+2*rho_a
    value[a,:nc]=np.einsum('ab,biP->aiP',-d,l[a,:nc])
    value[:nc,a]=value[a,:nc].swapaxes(0,1)
    value[a,a]=np.einsum('ab,P->abP',2*d,rho_c)+np.einsum('abcd,cdP->abP',g,l[a,a])
    return value


class OrbitalHessian:
    space=nc,na,no,a

    def __init__(self,archive,solver,large):
        # Reorder the projected frame into core, active, virtual. Keep its
        # first virtual columns, then extend by QR in orthonormal AO space.
        u=la.cholesky(np.fromfile('S.bin').reshape(n,n))
        cf=archive['coeff']
        qr=la.qr(u@cf,mode='full')[0]
        self.c=c=np.column_stack([cf,la.solve_triangular(u,qr[:,cf.shape[1]:])])
        self.orth=float(abs((u@c).T@(u@c)-np.eye(n)).max())
        if self.orth>1.e-10:
            raise ValueError('Extended MO frame is not orthogonal')
        self.l=large.reshape(n,n*q)
        self.h=h=np.fromfile('H.bin').reshape(n,n)
        self.p,self.r=np.where(np.repeat([0,1,2],[nc,na,n-no])[:,None]>
                               np.repeat([0,1,2],[nc,na,n-no])[None,:])
        x=c[:,:no]
        self.lo=lo=(x.T@self.l).reshape(no,n,q).transpose(1,0,2).copy().reshape(n,no*q)
        half=(c.T@lo).reshape(n,no,q)
        l=half[:no]
        rho=np.einsum('iiP->P',l[:nc,:nc])
        lc=lo.reshape(n,no,q)[:,:nc].copy().reshape(n,-1)
        self.fc=fc=c.T@(h+2*(large.reshape(n*n,q)@rho).reshape(n,n)-lc@lc.T)@c
        ecore=np.trace((c.T@h@c+fc)[:nc,:nc])+np.fromfile('enuc.bin')[0]
        del lc
        aa=l[a,a].copy().reshape(na*na,q)
        v=(aa@aa.T).reshape(na,na,na,na)
        w,z,ham,res=solver.solve(fc[a,a],v,True)
        self.states=z[:,:2].copy()
        self.ham=ham
        self.values=w[:3].copy()
        self.inactive=ecore
        self.energy=w[:2]+ecore
        self.orig=archive['original']
        self.overlap=np.abs(z[:,:2].T@(solver.p@archive['ci']))
        if min(np.diag(self.overlap))<.9999 or max(abs(self.energy-self.orig))>1.e-5:
            raise ValueError('Full-space replay differs from saved states')
        self.d,self.g=solver.densities(z[:,:2])
        self.dm=np.eye(no)*2
        self.dm[a,a]=self.d
        self.G=mixed_density(l,self.d,self.g).reshape(no,no*q)
        f=np.zeros((n,n))
        f[:,:no]=c.T@(h@x@self.dm+lo@self.G.T)
        self.grad=2*(f[self.p,self.r]-f[self.r,self.p])
        self.F=.5*(f+f.T)
        self.half=half
        self.coupling(half,solver,w,z)
        self.preconditioner(half)
        self.replay=dict(energy=self.energy.tolist(),delta=(self.energy-self.orig).tolist(),orthogonality=self.orth,
                         CI_overlap=self.overlap.tolist(),CI_residual=res.tolist(),grad_norm=float(la.norm(self.grad)),
                         grad_rms=float(la.norm(self.grad)/np.sqrt(len(self.grad))),grad_max=float(abs(self.grad).max()))

    def coupling(self,l,solver,w,z):
        # Map rotations to first derivatives of active integrals. The
        # 84*686 virtual-closed rotations only affect one-electron terms.
        i,j=solver.i,solver.j
        ac=l[a,:nc].reshape(na*nc,q)
        aa=l[a,a].reshape(64,q)
        ua=l[:,a].reshape(n*na,q)
        uc=l[:,:nc].reshape(n*nc,q)
        h=4*(uc@aa.T).reshape(n,nc,na,na)
        k=(ua@ac.T).reshape(n,na,na,nc).transpose(0,3,1,2)
        h-=k+k.swapaxes(2,3)
        cl=h[:,:,i,j]
        ux=(ua@aa.T).reshape(n,na,na,na)
        act=np.empty((n,na,len(solver.ops)))
        for b in range(na):
            dh=np.zeros((n,na,na))
            dh[:,b,:]=self.fc[:,a]
            dh[:,:,b]+=self.fc[:,a]
            dv=np.zeros((n,na,na,na,na))
            dv[:,b,:,:,:]=ux
            dv+=dv.swapaxes(1,2).copy()
            dv+=dv.transpose(0,3,4,1,2).copy()
            act[:,b]=solver.coefficients(dh,dv)
        p,r=self.p,self.r
        x=np.where(r<nc)[0]
        y=np.where(r>=nc)[0]
        b=np.where(p<no)[0]
        self.cx=x
        self.cy=np.concatenate((b,y))
        self.cl=cl[p[x],r[x]]
        self.act=np.concatenate((-act[r[b],p[b]-nc],act[p[y],r[y]-nc]))
        self.kernel=0.
        for root in range(2):
            actions=np.stack([op@z[:,root] for op in solver.ops])
            t=(actions@z[:,2:])/np.sqrt(w[2:]-w[root])
            self.kernel=self.kernel+t@t.T

    def correction(self,y):
        h=self.act.T@y[self.cy]
        npair=self.cl.shape[1]
        h[:npair]+=self.cl.T@y[self.cx]
        res=self.kernel@h
        delta=np.zeros_like(y)
        delta[self.cy]=self.act@res
        delta[self.cx]+=self.cl@res[:npair]
        return delta

    def preconditioner(self,half):
        # Canonical core and virtual denominators, natural-orbital weights.
        nc,na,no,a=self.space
        ax=half[:,a].copy().reshape(n,na*q)
        rho=np.einsum('ijP,ij->P',half[a,a],self.d)
        da=np.einsum('ab,pbQ->paQ',self.d,half[:,a]).reshape(n,na*q)
        fo=self.fc+self.c.T@(self.l.reshape(n*n,q)@rho).reshape(n,n)@self.c-.5*ax@da.T
        self.fo=fo
        self.occ,self.nat=la.eigh(self.d)
        self.ea=np.diag(self.nat.T@fo[a,a]@self.nat)
        self.ec,self.uc=la.eigh(fo[:nc,:nc])
        self.ev,self.uv=la.eigh(fo[no:,no:])
        self.den_ca=2*(2-self.occ[:,None])*np.maximum(self.ea[:,None]-self.ec[None,:],.05)
        self.den_va=2*self.occ[None,:]*np.maximum(self.ev[:,None]-self.ea[None,:],.05)
        self.den_vc=4*np.maximum(self.ev[:,None]-self.ec[None,:],.05)

    def precondition(self,y,mu):
        a0=y[:nc*na].reshape(na,nc)
        rest=y[nc*na:].reshape(n-no,no)
        def solve(block,left,right,den):
            return left@((left.T@block@right)/np.maximum(den-mu,.002))@right.T
        return np.concatenate((solve(a0,self.nat,self.uc,self.den_ca).ravel(),
                               np.hstack((solve(rest[:,:nc],self.uv,self.uc,self.den_vc),
                                          solve(rest[:,nc:],self.uv,self.nat,self.den_va))).ravel()))

    def matrix(self,y):
        k=np.zeros((n,n))
        k[self.p,self.r]=y
        k[self.r,self.p]=-y
        return k

    def apply(self,y):
        # E'' = 2 <delta O,delta F>+2 <K^2,C^T F>, where O collects
        # occupied columns, F=h O D+L_O (Gamma:L_OO). No dense Hessian.
        no=self.space[2]
        k=self.matrix(y)
        t=self.c@k[:,:no]
        dl=(t.T@self.lo).reshape(no,no,q)
        dl=dl+dl.swapaxes(0,1)
        dg=mixed_density(dl,self.d,self.g).reshape(no,no*q)
        df=self.h@t@self.dm+self.lo@dg.T
        lt=(t.T@self.l).reshape(no,n,q).transpose(1,0,2).copy().reshape(n,no*q)
        df+=lt@self.G.T
        u=-k@self.F
        u[:,:no]+=self.c.T@df
        return 2*(u[self.p,self.r]-u[self.r,self.p])-self.correction(y)

    def embed(self,trial,idx):
        delta=nc-int(trial['nc'])
        k=np.zeros((n,n))
        k[trial['p']+delta,trial['q']+delta]=trial['modes'][:,idx]
        return k[self.p,self.r]


def lowest(obj,trial,path,maxiter,tol,seed=0):
    start=time.monotonic()
    history=[]
    b=np.empty((len(obj.p),maxiter),order='F')
    a=np.empty_like(b)
    t=obj.embed(trial,seed)
    for k in range(maxiter):
        sub=b[:,:k]
        for _ in range(2):
            t-=sub@(sub.T@t)
        t/=la.norm(t)
        b[:,k]=t
        a[:,k]=obj.apply(t)
        x=b[:,:k+1]
        y=a[:,:k+1]
        small=x.T@y
        symmetry=float(np.max(abs(small-small.T)))
        w,r=la.eigh(.5*(small+small.T))
        v=x@r[:,0]
        residual=y@r[:,0]-w[0]*v
        info=dict(iter=k+1,eig=float(w[0]),residual=float(la.norm(residual)),symmetry=symmetry,
                  grad=float(v@obj.grad),elapsed=time.monotonic()-start)
        print(path.stem,info,flush=True)
        if k==0 and abs(w[0]-trial['eig'][seed])>1.e-8:
            raise ValueError('Failed Hessian embedding cross-check')
        history.append(info)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(replay=obj.replay,history=history,dimension=len(v),
                                       lifted=float(trial['eig'][seed]),tol=tol),indent=2)+'\n')
        tmp.replace(path)
        np.savez(path.with_suffix('.npz'),mode=v,coeff=obj.c,p=obj.p,q=obj.r,gradient=obj.grad)
        if info['residual']<=tol:
            break
        t=obj.precondition(residual,w[0])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('table',type=Path)
    ap.add_argument('projection',type=Path)
    ap.add_argument('small',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('labels',nargs='+')
    ap.add_argument('--maxiter',type=int,default=32)
    ap.add_argument('--tol',type=float,default=1.e-6)
    ap.add_argument('--seed',type=int,default=0)
    args=ap.parse_args()
    args.output.mkdir(exist_ok=True)
    ci=Singlet(args.table)
    large=np.memmap('L.bin',dtype='<f8',shape=(n,n,q),mode='r')
    for key in args.labels:
        start=time.monotonic()
        with np.load(args.projection/(key+'.npz')) as archive, np.load(args.small/(key+'.npz')) as trial:
            op=OrbitalHessian(archive,ci,large)
            print('Setup',key,time.monotonic()-start,op.replay,flush=True)
            lowest(op,trial,args.output/(key+'.json'),args.maxiter,args.tol,args.seed)
            del op
