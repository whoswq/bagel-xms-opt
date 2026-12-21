"""Precondition the full angular eigensolve by an exact dense active-rotation block."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import scipy.linalg as la
from full import OrbitalHessian, Singlet, n,q


def fixed_block(nc,d,g,fc,fo,f,xxaa,axax,xiaa):
    """Both adjacent blocks: X[u,a]=K[u,a], u in closed or virtual.
    xxaa=(u v|a b), axax=(u a|v b), xiaa=(u i|a b).
    The first nc rows in u and v are the closed shell, i is closed only.
    """
    m,na=len(fc),len(d)
    ic=np.eye(nc)
    # T[u a, v b]
    t=np.einsum('uv,ab->uavb',fc,d)
    t+=np.einsum('uvcd,abcd->uavb',xxaa,g,optimize=True)
    t+=2*np.einsum('ucvd,acbd->uavb',axax,g,optimize=True)
    # T[u a, b i]
    temp=axax[:,:,:nc,:]
    mix=-temp.swapaxes(1,3)+4*temp-xiaa.transpose(0,3,1,2)
    cross=np.einsum('ucib,ac->uaib',mix,d,optimize=True)
    t[:,:,:nc,:]-=cross
    t[:nc]-=cross.transpose(2,3,0,1)
    # T[a i,b j]
    cc=axax[:nc,:,:nc,:]
    t[:nc,:,:nc,:]+=2*np.einsum('ij,ab->iajb',ic,fo)-2*xxaa[:nc,:nc].swapaxes(1,2)+8*cc-2*cc.swapaxes(1,3)
    # Terms from second derivative of the exponential map.
    t-=np.einsum('uv,ab->uavb',np.eye(m),f[m:,m:])
    t-=np.einsum('uv,ab->uavb',f[:m,:m],np.eye(na))
    u=t.reshape(m*na,m*na)
    return u+u.T


class Refined(OrbitalHessian):
    def active_block(self):
        nc,na,no,a=self.space
        out=np.r_[0:nc,no:n]
        m=len(out)
        ua=self.half[out,a].reshape(m*na,q)
        aa=self.half[a,a].reshape(na*na,q)
        axax=(ua@ua.T).reshape(m,na,m,na)
        xiaa=(self.half[out,:nc].reshape(m*nc,q)@aa.T).reshape(m,nc,na,na)
        v=self.c[:,out]
        xx=self.l.reshape(n*n,q)@aa.T
        tmp=(v.T@xx.reshape(n,-1)).reshape(m,n,-1)
        xxaa=(v.T@tmp).reshape(m,m,na,na)
        order=np.r_[out,nc:no]
        h=fixed_block(nc,self.d,self.g,self.fc[np.ix_(out,out)],self.fo[a,a],
                      self.F[np.ix_(order,order)],xxaa,axax,xiaa)
        der=self.act.copy()
        der[:nc*na,:self.cl.shape[1]]+=self.cl[:nc*na]
        der[:nc*na]=-der[:nc*na].reshape(na,nc,-1).transpose(1,0,2).copy().reshape(nc*na,-1)
        h-=(der@self.kernel)@der.T
        self.active=(h+h.T)*.5
        self.blockeig,self.blockvec=la.eigh(self.active,driver='evr',subset_by_index=[0,5])
        # The shift below only affects convergence, not the Rayleigh quotient.
        shift=max(0.,1.e-4-self.blockeig[0])
        self.factor=la.cho_factor(self.active+shift*np.eye(len(h)),lower=True)

    def pack(self,active,cv=None):
        nc,na,no,_=self.space
        b=active.reshape(n-na,na)
        x=np.zeros((n-no,no))
        if cv is not None:
            x[:,:nc]=cv
        x[:,nc:]=b[nc:]
        return np.r_[-b[:nc].T.ravel(),x.ravel()]

    def unpack(self,y):
        nc,na,no,_=self.space
        closed=-y[:nc*na].reshape(na,nc).T
        rest=y[nc*na:].reshape(n-no,no)
        return np.vstack((closed,rest[:,nc:])).ravel(),rest[:,:nc]

    def precondition(self,y,mu):
        zz,cv=self.unpack(y)
        cross=(self.uv.T@cv@self.uc)/np.maximum(self.den_vc-mu,.01)
        return self.pack(la.cho_solve(self.factor,zz),self.uv@cross@self.uc.T)

    def random_start(self,rng,only_cv=False):
        raw=rng.standard_normal(len(self.p))
        zz,cv=self.unpack(raw)
        if only_cv:
            zz.fill(0.)
        zz=la.solve_triangular(self.factor[0],zz,lower=True,trans='T')
        return self.pack(zz,self.uv@(cv/np.sqrt(self.den_vc))@self.uc.T)


def solve(op,dest,tol,maxiter):
    start=time.monotonic()
    op.active_block()
    print(dest.stem,'active',op.blockeig,'s',time.monotonic()-start,flush=True)
    history=[]
    b=np.empty((len(op.p),maxiter),order='F')
    a=np.empty_like(b)
    seed=20261220
    rng=np.random.default_rng(seed)
    residual = eig = None
    for k in range(maxiter):
        if k<2:
            t=op.pack(op.blockvec[:,k])
        elif k<4:
            t=op.random_start(rng,only_cv=(k==3))
        elif k<12:
            # Expand two separate random Krylov sequences before homing
            # in on the softest vector in the combined subspace.
            t=op.precondition(a[:,k-2],0.)
        else:
            t=op.precondition(residual,eig[0])
        sub=b[:,:k]
        for _ in range(2):
            t-=sub@(sub.T@t)
        t/=la.norm(t)
        b[:,k]=t
        a[:,k]=op.apply(t)
        if k<2:
            test=op.unpack(a[:,k])[0]
            err=la.norm(test-op.blockeig[k]*op.blockvec[:,k])
            print('Active eigenvector embedding defect',err,flush=True)
            if err>1.e-7:
                raise ValueError('Inconsistent active block')
        x=b[:,:k+1]
        y=a[:,:k+1]
        ritz=x.T@y
        eig,vec=la.eigh((ritz+ritz.T)*.5)
        v=x@vec[:,0]
        residual=y@vec[:,0]-eig[0]*v
        info=dict(iter=k+1,eig=float(eig[0]),residual=float(la.norm(residual)),
                  symmetry=float(abs(ritz-ritz.T).max()),grad=float(v@op.grad),
                  elapsed=time.monotonic()-start)
        history.append(info)
        print(dest.stem,info,flush=True)
        if k>=12 and info['residual']<=tol:
            break
    result=dict(replay=op.replay,dimension=len(v),active_lowest=op.blockeig.tolist(),seed=seed,
                history=history,tol=tol)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez(dest.with_suffix('.npz'),mode=v,coeff=op.c,p=op.p,q=op.r,gradient=op.grad)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('table',type=Path)
    ap.add_argument('projection',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('labels',nargs='+')
    ap.add_argument('--maxiter',type=int,default=40)
    ap.add_argument('--tol',type=float,default=1.e-6)
    args=ap.parse_args()
    args.output.mkdir(exist_ok=True)
    ci=Singlet(args.table)
    large=np.memmap('L.bin',dtype='<f8',shape=(n,n,q),mode='r')
    for key in args.labels:
        with np.load(args.projection/(key+'.npz')) as archive:
            obj=Refined(archive,ci,large)
            print('Setup',key,obj.replay,flush=True)
            solve(obj,args.output/(key+'.json'),args.tol,args.maxiter)
            del obj
