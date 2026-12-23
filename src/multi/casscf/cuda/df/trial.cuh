// SPDX-License-Identifier: GPL-3.0-or-later
// Occupied-space kernels for a projected Hessian trial vector.
// Use T=[Tc,Ta] without a density factor. Move gamma from the trial
// into the two small occupied-space products. The AA blocks then carry
// Q'' and Q' through the same two reductions as J/K. No inverse of
// the (possibly singular) density is needed.
__global__ void cas_pair_rhs(const double* src, double* dst, int q, int c, int a, const double* g) {
  const int i=blockIdx.x, j=blockIdx.y, o=c+a;
  for (int k=threadIdx.x;k<q;k+=blockDim.x) {
    const size_t at=(size_t(j)*o+i)*q+k;
    double x=0.;
    if (i<c && j<c) x=2.*src[at];
    else if (!g) x=(i<c || j<c) ? src[at] : 0.;
    else if (i<c) {
      for (int l=0;l<a;++l) x+=src[(size_t(l+c)*o+i)*q+k]*g[l+a*(j-c)];
    } else if (j<c) {
      for (int l=0;l<a;++l) x+=g[i-c+a*l]*src[(size_t(j)*o+c+l)*q+k];
    } else x=-src[at];
    dst[at]=x;
  }
}

// From P = L_O T, form the symmetric active pair variation once.
__global__ void cas_active_db(const double* p, double* db, int q, int c, int a) {
  int i=blockIdx.x, j=blockIdx.y;
  if (i>j) return;
  for (int k=threadIdx.x;k<q;k+=blockDim.x) {
    double x=p[(size_t(j+c)*(c+a)+c+i)*q+k]+p[(size_t(i+c)*(c+a)+c+j)*q+k];
    db[(size_t(j)*a+i)*q+k]=x;
    if (i!=j) db[(size_t(i)*a+j)*q+k]=x;
  }
}

__global__ void cas_trace(const double* src, double* rho, int q, int c, int o, const double* g) {
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=q) return;
  double closed=0.;
  for (int l=0;l<c;++l) closed+=src[size_t(l)*(o+1)*q+k];
  double total=2.*closed;
  for (int i=c;i<o;++i) {
    if (g) {
      for (int j=c;j<o;++j) total+=src[(size_t(j)*o+i)*q+k]*g[j-c+(i-c)*(o-c)];
    } else total+=src[size_t(i)*(o+1)*q+k];
  }
  rho[k]=total;
  rho[q+k]=closed;
}

__global__ void cas_swap(const double* src, const double* rho, double* dst, int q, int c, int o,
                         const double* g, const double* dbG, bool direct_cc) {
  int i=blockIdx.x, j=blockIdx.y, a=o-c;
  if (direct_cc && i<c && j<c && i!=j && i*o+j>=a*a) return;
  // All decisions are block-uniform. RHS row j and column i multiply L_j.
  for (int k=threadIdx.x;k<q;k+=blockDim.x) {
    double value=0.;
    if (!g || (i<c && j<c)) {
      int scale=(i<c)+(j<c);
      if (scale) value=scale*src[(size_t(j)*o+i)*q+k];
      if (i==j) value-=4.*rho[(i<c ? 0 : q)+k];
    } else if (i<c) {
      for (int l=0;l<a;++l) value+=src[(size_t(c+l)*o+i)*q+k]*g[l+a*(j-c)];
    } else if (j<c) {
      for (int l=0;l<a;++l) value+=src[(size_t(j)*o+c+l)*q+k]*g[l+a*(i-c)];
    } else {
      size_t ji=size_t(i-c)*a+j-c;
      value=-4.*rho[q+k]*g[ji]-dbG[ji*q+k];
    }
    dst[(size_t(i)*o+j)*q+k]=value;
  }
}

// G[{mu,nu},i,j] = sum_P L[{mu,nu},P] RHS[P,i,j]. Keep the
// occupied pair ordered even though the AO pair is symmetric.
__global__ void cas_apply_pairs(const double* __restrict__ g,const double* __restrict__ trial,
                                double* __restrict__ out,int n,int o,size_t pairs) {
  const int mu=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,j=blockIdx.y,lane=threadIdx.x%32;
  if (mu>=n) return;
  double sum=0.;
  for (int i=0;i<o;++i) {
    auto column=g+size_t(i+j*o)*pairs;
    for (int nu=lane;nu<n;nu+=32) {
      const int high=max(mu,nu),low=min(mu,nu);
      sum+=column[high*(high+1)/2+low]*trial[i*n+nu];
    }
  }
  for (int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffffu,sum,d);
  if (!lane) out[mu+j*n]=-.25*sum;
}
