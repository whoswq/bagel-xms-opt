// SPDX-License-Identifier: GPL-3.0-or-later
// Real state-diagonal RDM only. Include in bagel::gpu after gram.cuh.
#pragma once
namespace guga_rdm {

// Project directly into [S | K]. For p<=q, S=E_pq+E_qp (also
// on the diagonal), K=E_pq-E_qp. Only strict pairs need K.
__global__ void project(int rows,int n,const unsigned* __restrict__ off,
                        const unsigned* __restrict__ links,const double* __restrict__ lut,
                        const double* __restrict__ c,double* __restrict__ out) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if (r>=rows) return;
  const int a=blockIdx.y,root=blockIdx.z,row=a*rows+r;
  double x=0.,y=0.;
  const unsigned end=off[row+1];
  #pragma unroll 2
  for (unsigned i=off[row];i<end;++i) {
    const unsigned code=links[i];
    const double v=guga::value(code,lut),u=c[root*rows+(code&guga::column_mask)];
    if (code&guga::reverse_bit) y+=v*u;
    else x+=v*u;
  }
  const int q=int(sqrtf(.25f+2.f*a)-.5f),p=a-q*(q+1)/2;
  out+=root*n*n*rows+r;
  out[a*rows]=p==q ? 2*x : x+y;
  if (p!=q) out[(n*(n+1)/2+a-q)*rows]=x-y;
}

__device__ inline int sym(int i,int j) {
  const int m=max(i,j);
  return m*(m+1)/2+min(i,j);
}

// For real c, <S c,K c> = <c,[S,K]c>/2. The commutator is
// one-body. gamma is symmetric and stored in triangular order.
__device__ inline double cross(int i,int j,int k,int l,const double* gamma) {
  return (j==k ? gamma[sym(i,l)] : 0.)-(j==l ? gamma[sym(i,k)] : 0.)
        +(i==k ? gamma[sym(j,l)] : 0.)-(i==l ? gamma[sym(j,k)] : 0.);
}

__global__ void restore(int n,const double* reduced,const double* gamma,double* one,double* gram) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x,nn=n*n;
  if (x>=nn*nn) return;
  const int s=blockIdx.y,p=n*(n+1)/2,u=nn-p;
  const int i=x%n,j=x/n%n,k=x/nn%n,l=x/nn/n;
  const int a=sym(i,j),b=sym(k,l);
  gamma+=s*p;
  const double* ss=reduced+s*p*p;
  const double* kk=reduced+gridDim.y*p*p+s*u*u;
  double v=ss[a+p*b];
  if (i!=j && k!=l)
    v+=((i<j)==(k<l) ? 1. : -1.)*kk[a-max(i,j)+u*(b-max(k,l))];
  // Passing the original (unsorted) pair includes the sign of K.
  v+=cross(i,j,k,l,gamma)+cross(k,l,i,j,gamma);
  gram[s*nn*nn+x]=.25*v;
  if (x<nn) one[s*nn+x]=gamma[a];
}
} // namespace guga_rdm

struct SplitRdm {
  CasCiGram left,right;
  Buffer<> gamma,reduced;

  template<class Op>
  void apply(cublasHandle_t blas,Op& op,int states,const double* c,
             double* one,double* gram) {
    const int n=op.n,k=op.rows,p=op.pairs,u=p-n;
    const int stride=k*n*n;
    double* a=op.panels.p;
    const auto& g=op.graph;
    gamma.resize(states*p);
    reduced.resize(states*(p*p+u*u));
    guga_rdm::project<<<dim3((k+127)/128,p,states),128>>>(k,n,g.off.p,g.links.p,g.lut.p,c,a);
    check(cudaGetLastError());
    const double half=.5,zero=0.;
    check(cublasDgemmStridedBatched(blas,CUBLAS_OP_T,CUBLAS_OP_N,p,1,k,&half,
        a,k,stride,c,k,k,&zero,gamma.p,p,p,states));
    const dim3 grid((n*n*n*n+127)/128,states);
    left.apply(blas,p,p,k,a,stride,a,stride,reduced.p,states);
    const double* b=a+k*p;
    right.apply(blas,u,u,k,b,stride,b,stride,reduced.p+states*p*p,states);
    guga_rdm::restore<<<grid,128>>>(n,reduced.p,gamma.p,one,gram);
    check(cudaGetLastError());
  }
};
