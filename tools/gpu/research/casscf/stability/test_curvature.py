"""Small deterministic synthetic checks, including finite CI re-solves."""
import argparse
from pathlib import Path
import numpy as np
import scipy.linalg as la
from curvature import Endpoint
from refine import fixed_block
from singlet import Singlet


def check(path):
    n,nc,nv=14,3,3
    rng=np.random.default_rng(8213)
    h=.015*rng.standard_normal((n,n))
    h=h+h.T+np.diag(np.arange(n)*.15-1.5)
    L=.02*rng.standard_normal((n,n,25))
    L+=L.swapaxes(0,1).copy()
    v=np.einsum('ijQ,klQ->ijkl',L,L)
    ci=Singlet(path)
    c=np.arange(nc)
    a=np.arange(nc,nc+8)
    out=np.r_[c,nc+8:n]
    fc=h+2*np.einsum('ijpp->ij',v[:,:,:nc,:nc])-np.einsum('ipjp->ij',v[:,:nc,:,:nc])
    w,z,_,_=ci.solve(fc[np.ix_(a,a)],v[np.ix_(a,a,a,a)])
    obj=Endpoint(dict(nc=nc,nv=nv,h=h,L=L,L_sha256='synthetic',frozen=0.,csf_sha256=ci.sha256,
                      ci=ci.p.T@z[:,:2],input_rms=0.,original=w[:2],orthogonality=0.),ci)
    obj.diagonalize()
    f=h@obj.d.T+v.reshape(n,-1)@obj.g.reshape(n,-1).T
    fo=h+np.einsum('ijpq,pq->ij',v,obj.d)-.5*np.einsum('ipjq,pq->ij',v,obj.d)
    order=np.r_[out,a]
    sub=fixed_block(nc,obj.d[np.ix_(a,a)],obj.g[np.ix_(a,a,a,a)],fc[np.ix_(out,out)],
                    fo[np.ix_(a,a)],((f+f.T)/2)[np.ix_(order,order)],
                    v[np.ix_(out,out,a,a)],v[np.ix_(out,a,out,a)],v[np.ix_(out,c,a,a)])
    angular=np.zeros((n,n,len(obj.p)))
    angular[obj.p,obj.q]=np.eye(len(obj.p))
    rotation=(angular-angular.swapaxes(0,1))[np.ix_(out,a)].reshape(len(out)*8,-1)
    np.testing.assert_allclose(sub,rotation@obj.fixed@rotation.T,rtol=1.e-11,atol=1.e-11)
    x=rng.standard_normal(len(obj.p))
    x/=la.norm(x)
    y=obj.generator(x)
    t=5.e-4
    plus=obj.displaced(t,y)
    minus=obj.displaced(-t,y)
    for label in ('fixed','relaxed'):
        num=(plus[label]+minus[label])/t**2
        exact=x@getattr(obj,label)@x
        np.testing.assert_allclose(num,exact,rtol=2.e-6,atol=1.e-6)
        np.testing.assert_allclose((plus[label]-minus[label])/(2*t),x@obj.grad,atol=1.e-7)
    gauge=np.zeros_like(y)
    gauge[nc,nc+1],gauge[nc+1,nc]=-1.,1.
    null=obj.displaced(.1,gauge)
    if abs(null['relaxed'])>1.e-11 or abs(null['fixed'])<1.e-9:
        raise AssertionError(null)
    print('Active block, re-solved CI gradient, both curvatures and gauge passed.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('table',type=Path)
    check(ap.parse_args().table)
