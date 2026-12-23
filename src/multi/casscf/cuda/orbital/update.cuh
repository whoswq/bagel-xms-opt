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

// The small, irregular products after the DF response are launch bound.
// Assign a warp to each output. Keep the exact CA, VA, VC orientations,
// including both orientations of the active density.
namespace orbital {
struct Matrix {
  const double* ptr;
  int ld;
  __device__ double operator()(int i,int j) const { return ptr[j*ld+i]; }
};
struct Action {
  int n,c,a,v;
  Matrix mo,fc,f,q,g,h,x,y,z;
};

__device__ inline double sum(double value) {
  for (int d=16;d;d/=2) value+=__shfl_down_sync(0xffffffffu,value,d);
  return value;
}

// Combine all CA and VA terms followed by right multiplication by gamma.
// The VC terms use Y gamma and F^C_VA gamma in their original order.
__global__ void intermediates(Action op,double* work,double* yg,double* fg) {
  const auto& [n,c,a,v,mo,fc,f,q,g,h,x,y,z]=op;
  const int lane=threadIdx.x%32;
  const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,j=blockIdx.y;
  if (row>=c+v) return;
  const int o=c+a;
  double w=0.;
  if (row<c) {
    for (int k=lane;k<c;k+=32) w+=2.*fc(row,k)*x(k,j);
    for (int k=lane;k<v;k+=32) w-=2.*fc(o+k,row)*y(k,j)+z(k,row)*fc(o+k,c+j);
  } else {
    const int i=row-c;
    for (int k=lane;k<v;k+=32) w+=2.*fc(o+i,o+k)*y(k,j);
    for (int k=lane;k<c;k+=32) w-=2.*fc(o+i,k)*x(k,j)+z(i,k)*fc(k,c+j);
    double u=0.,b=0.;
    for (int k=lane;k<a;k+=32) {
      u+=y(i,k)*g(k,j);
      b+=fc(o+i,c+k)*g(k,j);
    }
    u=sum(u);
    b=sum(b);
    if (!lane) { yg[i+j*v]=u; fg[i+j*v]=b; }
  }
  w=sum(w);
  if (!lane) work[row+j*(c+v)]=w;
}

__global__ void complete(Action op,Matrix response,Matrix w,Matrix yg,Matrix fg,double* out) {
  const auto& [n,c,a,v,mo,fc,f,q,g,h,x,y,z]=op;
  const int lane=threadIdx.x%32,at=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  const int o=c+a;
  double r=0.;
  if (at<c*a) {
    const int i=at%c,j=at/c;
    for (int k=lane;k<n;k+=32) r+=8.*(response(k,i)*mo(k,c+j)-mo(k,i)*response(k,c+j));
    for (int k=lane;k<c;k+=32) r-=4.*f(i,k)*x(k,j);
    for (int k=lane;k<v;k+=32) r+=z(k,i)*(4.*f(o+k,c+j)-q(o+k,j))+2.*f(o+k,i)*y(k,j);
    for (int k=lane;k<a;k+=32)
      r+=w(i,k)*g(k,j)+x(i,k)*(4.*f(c+k,c+j)-h(k,j)-q(c+k,j)-q(c+j,k));
  } else if (at<c*a+v*a) {
    const int i=(at-c*a)%v,j=(at-c*a)/v;
    for (int k=lane;k<n;k+=32) r+=8.*mo(k,o+i)*response(k,c+j);
    for (int k=lane;k<c;k+=32) r+=2.*f(o+i,k)*x(k,j)-z(i,k)*(2.*f(k,c+j)+q(k,j));
    for (int k=lane;k<a;k+=32) r+=w(c+i,k)*g(k,j)-y(i,k)*(h(k,j)+q(c+k,j)+q(c+j,k));
  } else if (at<c*a+v*o) {
    const int i=(at-c*a-v*a)%v,j=(at-c*a-v*a)/v;
    for (int k=lane;k<n;k+=32) r+=8.*mo(k,o+i)*response(k,j);
    for (int k=lane;k<v;k+=32) r+=4.*f(o+i,o+k)*z(k,j);
    for (int k=lane;k<c;k+=32) r-=4.*z(i,k)*f(k,j);
    for (int k=lane;k<a;k+=32)
      r+=(4.*f(o+i,c+k)-q(o+i,k)-fg(i,k))*x(j,k)-y(i,k)*(2.*f(j,c+k)+q(j,k))-yg(i,k)*fc(j,c+k);
  } else return;
  r=sum(r);
  if (!lane) out[at]=r;
}
} // namespace orbital
