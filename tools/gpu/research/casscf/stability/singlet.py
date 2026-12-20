"""Exact, spin-adapted active-space Hamiltonian and its linear coefficient map."""
import hashlib
import math
import struct
import numpy as np
from scipy import sparse
import scipy.linalg as la


class Singlet:
    def __init__(self, path, orbitals=8, pairs=4):
        self.sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open('rb') as f:
            magic,m,na,nb,nd,n,nz=struct.unpack('<8s6Q',f.read(56))
            det=math.comb(orbitals,pairs)**2
            count=det-math.comb(orbitals,pairs-1)*math.comb(orbitals,pairs+1)
            if (magic,m,na,nb,nd,n)!=(b'BGCSF01\n',orbitals,pairs,pairs,det,count):
                raise ValueError(f'Expected the CAS({2*pairs},{orbitals}) singlet table')
            self.m,self.pairs=m,pairs
            def csr(rows,cols):
                ptr=np.fromfile(f,dtype='<u8',count=rows+1)
                col=np.fromfile(f,dtype='<u4',count=int(ptr[-1]))
                val=np.fromfile(f,dtype='<f8',count=int(ptr[-1]))
                return sparse.csr_matrix((val,col,ptr),shape=(rows,cols))
            self.p=csr(n,nd)
            ex=csr(m*m*n,n)
            if f.read(1) or ex.nnz!=nz:
                raise ValueError('Invalid excitation data')
        self.n=n
        self.i,self.j=np.tril_indices(m)
        self.x,self.y=np.tril_indices(len(self.i))
        # E[p,q] creates p and annihilates q. Symmetric one-body operators
        # S[p,q] = E[p,q]+E[q,p] off diagonal, E[p,p] on the diagonal.
        self.s=[]
        for i,j in zip(self.i,self.j):
            a=ex[(i+j*m)*n:(i+j*m+1)*n]
            self.s.append((a+a.T).tocsr() if i!=j else a)
        # Two-body terms in the compressed pair-pair basis. Compensation for
        # single contractions E_ij E_kl -> delta_jk E_il goes in coefficients.
        self.ops=list(self.s)
        for x,y in zip(self.x,self.y):
            product=self.s[x]@self.s[y]
            self.ops.append(.5*product if x==y else .5*(product+product.T))
        self.map=sparse.vstack([a.reshape((1,n*n)) for a in self.ops],format='csr')

    def coefficients(self, h, v):
        u=h-.5*np.einsum('...ikkj->...ij',v)
        i,j,x,y=self.i,self.j,self.x,self.y
        return np.concatenate([u[...,i,j],v[...,i[x],j[x],i[y],j[y]]],axis=-1)

    def hamiltonian(self, h, v):
        result=(self.map.T @ self.coefficients(h,v)).reshape(self.n,self.n)
        return (result+result.T)*.5

    def solve(self, h, v, full=False):
        a=self.hamiltonian(h,v)
        w,c=la.eigh(a,driver='evd' if full else 'evr',subset_by_index=None if full else [0,2])
        residual=la.norm(a@c[:,:3]-c[:,:3]*w[:3],axis=0)
        if not np.isfinite(w).all() or np.max(residual)>1.e-11 or np.min(np.diff(w[:3]))<1.e-8:
            raise ValueError('Inadequate eigensolve or unseparated lowest three singlets')
        return w,c,a,residual

    def response(self, dh, dv, w, c):
        # -2/2 sum_{i=0,1;j>=2} b_ji b_ji^T/(Ej-Ei). Internal-state terms
        # cancel algebraically for the equally weighted two-state objective.
        coeff=self.coefficients(dh,dv)
        response=0.
        for state in range(2):
            actions=np.stack([a@c[:,state] for a in self.ops],axis=0)
            b=(coeff@actions)@c[:,2:]
            b/=np.sqrt(w[2:]-w[state])
            response=response+b@b.T
        return response

    def densities(self, roots):
        # Only pair-symmetric parts of the spin-summed RDMs contract with
        # real chemists' integrals. Keep D and Gamma in that representation.
        y=np.stack([op@roots for op in self.s])
        y[self.i!=self.j]*=.5
        m=self.m
        b=np.zeros((m,m,*roots.shape))
        b[self.i,self.j]=b[self.j,self.i]=y
        d=np.einsum('ijpr,pr->ij',b,roots)/2
        a=b.reshape(m*m,-1)
        g=(a@a.T/2).reshape(m,m,m,m)-np.einsum('jk,il->ijkl',np.eye(m),d)
        g=(g+g.swapaxes(0,1))*.5
        g=(g+g.swapaxes(2,3))*.5
        return d,g
