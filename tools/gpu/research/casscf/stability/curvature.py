"""Analytic fixed-CI and relaxed-CI angular Hessians in a retained orbital space."""
import numpy as np
import scipy.linalg as la


def embedded_densities(d,g,n,nc):
    """Full RDMs in the retained space with doubly occupied spectators."""
    p=np.diag((np.arange(n)<nc).astype(float))
    a=slice(nc,nc+8)
    active=np.zeros((n,n))
    active[a,a]=d
    gamma=np.zeros((n,n,n,n))
    gamma[a,a,a,a]=g
    # 2 Gamma_J - Gamma_K for doubly occupied orbitals, including their
    # direct and exchange coupling to the embedded active spin density.
    gamma+=2*np.einsum('ij,kl->ijkl',p,p+active)
    gamma+=2*np.einsum('ij,kl->ijkl',p+active,p)
    gamma-=np.einsum('ik,jl->ijkl',p,p+active*.5)
    gamma-=np.einsum('il,jk->ijkl',p,p+active*.5)
    gamma-=.5*np.einsum('ik,jl->ijkl',active,p)
    gamma-=.5*np.einsum('il,jk->ijkl',active,p)
    return 2*p+active,gamma


def fixed_hessian(h,v,d,g,p,q):
    n=len(d)
    z=n*n
    f=h@d.T+v.reshape(n,-1)@g.reshape(n,-1).T
    grad=2*(f[p,q]-f[q,p])
    # H is the derivative of the gradient, symmetrized to obtain the
    # exponential-coordinate Hessian away from exact orbital stationarity.
    t=(v.reshape(z,z)@g.reshape(z,z).T).reshape(n,n,n,n)
    t+=np.einsum('ux,vy->uxvy',h,d)
    b=v.swapaxes(1,2).reshape(z,z)
    c=g.swapaxes(1,2).reshape(z,z)
    t+=2*(b@c.T).reshape(n,n,n,n)
    def block(i,j):
        x,y=p[None,:],q[None,:]
        r,s=i[:,None],j[:,None]
        return ((r==y)*f[x,s]-(r==x)*f[y,s]+t[r,x,s,y]-t[r,y,s,x])
    hess=block(p,q)-block(q,p)
    return grad,hess+hess.T


def derivatives(f,v,nc,p,q):
    a=slice(nc,nc+8)
    # Infinitesimal generator K[p,q]=+1, K[q,p]=-1.
    col=np.arange(nc,nc+8)[None,:]
    insert_q=col==q[:,None]
    insert_p=col==p[:,None]
    dh=insert_q[:,:,None]*f[p,None,a]-insert_p[:,:,None]*f[q,None,a]
    dh=dh+dh.swapaxes(1,2)
    # Here p lies outside C, so only q can move the closed projector.
    delta=4*v[p,q,a,a]-v[p,a,q,a]-v[q,a,p,a]
    dh+=(q<nc)[:,None,None]*delta
    dv=(insert_q[:,:,None,None,None]*v[p,None,a,a,a]-
        insert_p[:,:,None,None,None]*v[q,None,a,a,a])
    dv+=dv.swapaxes(1,2).copy()
    dv+=dv.transpose(0,3,4,1,2).copy()
    return dh,dv


class Endpoint:
    def __init__(self,archive,solver):
        self.ci=solver
        if str(archive['csf_sha256'])!=solver.sha256:
            raise ValueError('Wrong CSF table')
        self.nc=nc=int(archive['nc'])
        self.nv=int(archive['nv'])
        self.h=h=archive['h']
        self.L=m=archive['L']
        self.frozen=float(archive['frozen'])
        self.n=n=len(h)
        self.a=a=slice(nc,nc+8)
        self.v=v=(m.reshape(n*n,-1)@m.reshape(n*n,-1).T).reshape(n,n,n,n)
        self.f=f=h+2*np.einsum('ijpp->ij',v[:,:,:nc,:nc])-np.einsum('ipjp->ij',v[:,:nc,:,:nc])
        self.inactive=core=float(np.trace((h+f)[:nc,:nc]))
        self.w,self.c,self.hamiltonian,res=solver.solve(f[a,a],v[a,a,a,a],full=True)
        original=solver.p@archive['ci']
        roots=self.c[:,:2]
        self.d,self.g=embedded_densities(*solver.densities(roots),n,nc)
        self.energy=self.w[:2]+self.frozen+core
        self.baseline=core+self.w[:2].mean()
        self.rdm_energy=(np.einsum('ij,ij->',h,self.d)+.5*np.einsum('ijkl,ijkl->',self.v,self.g))
        self.overlap=np.abs(roots.T@original)
        if abs(self.rdm_energy-self.baseline)>1.e-9 or min(np.diag(self.overlap))<.9999:
            raise ValueError(f'Inconsistent replay {self.rdm_energy} vs {self.baseline}, CI={self.overlap}')
        self.trace=dict(energies=self.energy.tolist(),archived=archive['original'].tolist(),
                        replay_delta=(self.energy-archive['original']).tolist(),overlap=self.overlap.tolist(),
                        orbital_rms_original=float(archive['input_rms']),energy_rdm_defect=self.rdm_energy-self.baseline,
                        eig_residual=res.tolist(),E2_minus_E1=float(self.w[2]-self.w[1]),
                        orthogonality=float(archive['orthogonality']),L_sha256=str(archive['L_sha256']))
        labels=np.repeat([0,1,2],[nc,8,self.nv])
        self.p,self.q=np.where(labels[:,None]>labels[None,:])

    def diagonalize(self):
        grad,self.fixed=fixed_hessian(self.h,self.v,self.d,self.g,self.p,self.q)
        dh,dv=derivatives(self.f,self.v,self.nc,self.p,self.q)
        response=self.ci.response(dh,dv,self.w,self.c)
        self.relaxed=self.fixed-response
        self.grad=grad
        self.eig,self.vectors=la.eigh(self.relaxed,driver='evd')
        self.fix_eig=la.eigvalsh(self.fixed,subset_by_index=[0,5])
        eig=self.eig
        self.trace.update(dimension=len(eig),fixed_lowest=self.fix_eig.tolist(),
                          relaxed_lowest=eig[:12].tolist(),negatives=int((eig < -1.e-7).sum()),
                          near_zero=int((abs(eig)<=1.e-7).sum()),grad_rms=float(la.norm(grad)/np.sqrt(len(grad))),
                          grad_max=float(abs(grad).max()),grad_norm=float(la.norm(grad)),
                          eig_residual_min=float(la.norm(self.relaxed@self.vectors[:,0]-eig[0]*self.vectors[:,0])))
        return self.trace

    def generator(self,vec):
        k=np.zeros_like(self.h)
        k[self.p,self.q]=vec
        k[self.q,self.p]=-vec
        return k

    def displaced(self,angle,k):
        u=la.expm(angle*k)
        c=u[:,:self.nc]
        a=u[:,self.a]
        # Rebuild all active orbitals and the retained closed-shell potential
        # directly from the rotated DF integrals, independent of the Hessian.
        n=self.n
        l=u[:,:self.nc+8].T@self.L.reshape(n,-1)
        l=l.reshape(self.nc+8,n,-1)
        m=u[:,:self.nc+8].T@l
        nc=self.nc
        h=u.T@self.h@u
        rho=np.einsum('iip->p',m[:nc,:nc])
        core=(2*np.trace(h[:nc,:nc])+2*rho@rho-np.einsum('ijp,ijp',m[:nc,:nc],m[:nc,:nc]))
        ac=m[nc:,:nc].copy().reshape(8,-1)
        aa=m[nc:,nc:].copy().reshape(64,-1)
        heff=h[self.a,self.a]+2*(aa@rho).reshape(8,8)-ac@ac.T
        eri=(aa@aa.T).reshape(8,8,8,8)
        w,z,ham,r=self.ci.solve(heff,eri)
        c0=self.c[:,:2]
        # Difference against the undisplaced Hamiltonian before adding the
        # frozen constant. This avoids cancellation of the ~1000 Eh offset.
        dfixed=core-self.inactive+.5*np.trace(c0.T@(ham-self.hamiltonian)@c0)
        drelaxed=core-self.inactive+.5*((w[0]-self.w[0])+(w[1]-self.w[1]))
        return dict(angle=angle, fixed=float(dfixed),relaxed=float(drelaxed),
                    residual=float(max(r)),min_ci_projection=float(np.abs(np.diag(c0.T@z[:,:2])).min()),
                    gap12=float(w[2]-w[1]))

    def test(self,index=0,steps=(.01,.005,.0025)):
        y=self.vectors[:,index]
        k=self.generator(y)
        p,q=self.p,self.q
        nc=self.nc
        blocks=[(p<nc+8),(p>=nc+8)&(q<nc),q>=nc]
        report=dict(index=index, fixed=float(y@self.fixed@y),relaxed=float(self.eig[index]),
                    grad=float(y@self.grad),norm2_CA_CV_AV=[float(y[b]@y[b]) for b in blocks],samples=[])
        for h in steps:
            minus=self.displaced(-h,k)
            plus=self.displaced(h,k)
            rec=dict(h=h,minus=minus,plus=plus)
            for name in ['fixed','relaxed']:
                rec[name+'_curvature']=(plus[name]+minus[name])/h**2
                rec[name+'_slope']=(plus[name]-minus[name])/(2*h)
            report['samples'].append(rec)
        return report
