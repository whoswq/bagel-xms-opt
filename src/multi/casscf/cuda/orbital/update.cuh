// SPDX-License-Identifier: GPL-3.0-or-later
// Included in bagel::gpu.
// The scaled integer response is sensitive to last-bit changes in the
// trial. Form both terms independently in AO order before adding them,
// using the verified B*A contraction block for the virtual dimension.
__global__ void cas_trial_columns(const double* __restrict__ mo,const double* __restrict__ rot,
                                  double* __restrict__ trial,int n,int c,int a,int v,int block) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
  if (i>=n) return;
  const int o=c+a;
  const bool closed=j<c;
  const double* y=rot+size_t(c)*a+size_t(v)*(closed ? a+j : j-c);
  const double* virt=mo+size_t(o)*n;
  double x=0.;
  for (int start=0;start<v;) {
    const int left=v-start;
    const int end=start+(left<=block ? left : left>=2*block ? block : (left+1)/2);
    double part=0.;
#pragma unroll 8
    for (int k=start;k<end;++k) part=__fma_rn(virt[k*n+i],y[k],part);
    x+=part;
    start=end;
  }
  double z=0.;
  if (closed) {
    for (int k=0;k<a;++k) z=__fma_rn(mo[(c+k)*n+i],rot[k*c+j],z);
  } else {
    for (int k=0;k<c;++k) z=__fma_rn(mo[k*n+i],rot[(j-c)*c+k],z);
    z=-z;
  }
  trial[j*n+i]=x+z;
}

// For the skew generator [D -B^T; B 0] set
// Z=diag(I,B), H=[D -I; I 0]. Then K=Z H Z^T, even for singular B.
// Only the upper right block of H Z^T Z differs from H.
__global__ void cas_generator(const double* ca,const double* gram,double* h,double* hg,int c,int o) {
  const int i=threadIdx.x+blockIdx.x*blockDim.x,j=threadIdx.y+blockIdx.y*blockDim.y;
  if (i>=o || j>=o) return;
  const int ld=2*o,at=i+j*ld;
  const double d=i<c && j>=c ? -ca[i+c*(j-c)] : j<c && i>=c ? ca[j+c*(i-c)] : 0.;
  const double eye=i==j ? 1. : 0.;
  h[at]=hg[at]=d;
  h[at+o]=hg[at+o]=eye;
  h[at+o*ld]=-eye;
  hg[at+o*ld]=-gram[i+o*j];
  h[at+o+o*ld]=hg[at+o+o*ld]=0.;
}
