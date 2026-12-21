// SPDX-License-Identifier: GPL-3.0-or-later
// Included in bagel::gpu.
#pragma once
namespace ci_denom {

// RotFile stores the CA, VA and VC blocks consecutively, column major.
// Only the two Fock diagonals and the active block of the core Fock enter.
__global__ void fock(int c,int a,int v,const double* fc,const double* fa,const double* fcaa,
                     const double* r1,double* d) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x;
  if (x<(c+v)*a) {
    const bool closed=x<c*a;
    const int i=closed ? x/c : (x-c*a)/v;
    const int p=c+i,j=closed ? x%c : c+a+(x-c*a)%v;
    double fcd=0.;
    for (int t=0;t<a;++t) fcd+=fcaa[i+a*t]*r1[t+a*i];
    const double fj=2.*fc[j]*r1[i*(a+1)];
    d[x]=closed ? 4.*(fc[p]+fa[p])-4.*(fc[j]+fa[j])-2.*fcd+fj : fj-2.*fcd;
  } else if (x<(c+v)*a+c*v) {
    const int y=x-(c+v)*a,i=y/v,j=c+a+y%v;
    d[x]=4.*(fc[j]+fa[j])-4.*(fc[i]+fa[i]);
  }
}

// L_AA_G = L_AA * rdm2 is already available from the Fock build.
// Contract the two (q,a) slices for t directly, avoiding a second
// construction of (kl|mt) = L_AA(:,kl)^T L_AA(:,mt).
constexpr int threads=256;
__global__ void active(int c,int a,int v,int q,const double* aa,const double* aag,
                       const double* r2,double* rdmk,double* d) {
  const int t=blockIdx.x,lane=threadIdx.x;
  __shared__ double partial[threads];
  double sum=0.;
  for (int i=lane;i<q*a;i+=threads) {
    const size_t k=size_t(t)*q*a+i;
    sum+=aa[k]*aag[k];
  }
  partial[lane]=sum;
  for (int stride=threads/2;stride;stride/=2) {
    __syncthreads();
    if (lane<stride) partial[lane]+=partial[lane+stride];
  }
  __syncthreads();
  const double e2=-2.*partial[0];
  for (int i=lane;i<c;i+=threads) d[i+c*t]+=e2;
  for (int i=lane;i<v;i+=threads) d[c*a+i+v*t]+=e2;
  for (int i=lane;i<a*a;i+=threads) {
    const int k=i%a,j=i/a;
    rdmk[i+a*a*t]=r2[k+a*(t+a*(j+a*t))]+r2[k+a*(t+a*(t+a*j))];
  }
}

// Only diagonal Gamma and gamma sources are needed for project_sources.
__global__ void sources(int a,int q,const double* aa,const double* aag,
                        const double* r1,double* w) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x;
  if (x>=q*a) return;
  const int t=x/q;
  const size_t base=x%q+size_t(q)*a*t;
  double sum=0.;
  for (int k=0;k<a;++k) sum+=aa[base+q*k]*(r1[k+a*t]-(k==t ? 1. : 0.));
  w[x]=aag[base+q*t];
  w[x+q*a]=sum;
}

__global__ void finish(int c,int a,int v,const double* r1,const double* mcaa,
                       const double* vd,const double* cd,double* d) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x;
  if (x<c*a) {
    // Only the diagonal in the last two indices of mcaa * (I-rdm1).
    const int i=x/c;
    double sum=0.;
    for (int t=0;t<a;++t) sum+=mcaa[x+c*a*t]*r1[t+a*i];
    d[x]+=12.*(mcaa[x+c*a*i]-sum);
    d[x]+=2.*cd[x];
    d[x]+=4.*cd[x+c*a];
  } else if (x<(c+v)*a) {
    d[x]+=2.*vd[v*c+x-c*a];
  } else if (x<(c+v)*a+c*v) {
    d[x]-=4.*vd[x-(c+v)*a];
  }
}
} // namespace ci_denom

struct CasCIDenomImpl final : CasCIDenom {
  cublasHandle_t blas;
  vector<double> fock_input;
  Buffer<> r1,r2,aa,aag,mcaa,gav,rdmk,w,d,vd,cd;
  size_t calls=0;
  explicit CasCIDenomImpl(cublasHandle_t handle) : blas(handle) {}

  void fock(int c,int a,int v,const double* cfock,const double* afock,
            const double* rdm1,double* denom) override {
    const int n=c+a+v,len=(c+v)*a+c*v;
    // Pack the current inputs afresh, including on a denominator retry.
    // Keep rdm1 first so active() and finish() can reuse the same buffer.
    const size_t p=size_t(a)*a;
    fock_input.resize(2*(p+n));
    std::copy_n(rdm1,p,fock_input.data());
    auto diag=fock_input.data()+p;
    for (int i=0;i<n;++i) {
      const size_t at=size_t(i)*(n+1);
      diag[i]=cfock[at];
      diag[n+i]=afock[at];
    }
    for (int j=0;j<a;++j)
      std::copy_n(cfock+c+size_t(n)*(c+j),a,diag+2*n+a*j);
    r1.upload(fock_input);
    d.resize(len);
    const double* fc=r1.p+p;
    ci_denom::fock<<<(len+255)/256,256>>>(c,a,v,fc,fc+n,fc+2*n,r1.p,d.p);
    check(cudaGetLastError());
    d.download(denom,len);
  }

  void active(int c,int a,int v,int q,const double* laa,const double* laa_g,
              const double* rdm1,const double* rdm2,const double* mcaa_host,
              const double* gav_host,const double* denom,double* active_sources) override {
    const int p=a*a;
    aa.upload(laa,size_t(q)*p);
    aag.upload(laa_g,size_t(q)*p);
    r1.upload(rdm1,p);
    r2.upload(rdm2,size_t(p)*p);
    mcaa.upload(mcaa_host,size_t(c)*p);
    gav.upload(gav_host,size_t(v)*p);
    d.upload(denom,(c+v)*a+c*v);
    rdmk.resize(size_t(a)*p);
    w.resize(size_t(2)*q*a);
    ci_denom::active<<<a,ci_denom::threads>>>(c,a,v,q,aa.p,aag.p,r2.p,rdmk.p,d.p);
    ci_denom::sources<<<(q*a+255)/256,256>>>(a,q,aa.p,aag.p,r1.p,w.p);
    check(cudaGetLastError());
    const double one=1.,two=2.;
    check(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,c,a,p,&two,mcaa.p,c,rdmk.p,p,&one,d.p,c));
    check(cublasDgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,v,a,p,&two,gav.p,p,rdmk.p,p,&one,d.p+c*a,v));
    w.download(active_sources,size_t(2)*q*a);
  }

  void finish(int c,int a,int v,const double* virtual_diag,const double* closed_diag,
              double* denom) override {
    const int len=(c+v)*a+c*v;
    vd.upload(virtual_diag,size_t(v)*(c+a));
    cd.upload(closed_diag,size_t(c)*2*a);
    ci_denom::finish<<<(len+255)/256,256>>>(c,a,v,r1.p,mcaa.p,vd.p,cd.p,d.p);
    check(cudaGetLastError());
    d.download(denom,len);
    ++calls;
  }
};
