// SPDX-License-Identifier: GPL-3.0-or-later
// Trial products only. The geometry is immutable, so one dense layout can
// serve every Krylov vector. P has stride q in both the output and L_O.
namespace trial32 {
__global__ void expand(const double* tri,float* l,int n,int q,size_t m,bool planes) {
  __shared__ float tile[32][33];
  const int i=blockIdx.z, j=blockIdx.y*32, p=blockIdx.x*32;
  const int x=threadIdx.x;
  for (int y=threadIdx.y;y<32;y+=8) {
    const int mu=j+(planes ? x : y), r=p+(planes ? y : x);
    if (mu<n && r<q) {
      const size_t pair=triangle(max(i,mu))+min(i,mu);
      tile[mu-j][r-p]=float(tri[planes ? m*r+pair : pair*q+r]);
    }
  }
  __syncthreads();
  for (int y=threadIdx.y;y<32;y+=8)
    if (j+y<n && p+x<q) l[(size_t(i)*n+j+y)*q+p+x]=tile[y][x];
}
template<class T,class U>
__global__ void convert(const T* x,U* y,int len) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<len) y[i]=U(x[i]);
}
template<class T,class U>
inline void cast(const T* x,U* y,int len) {
  convert<<<(len+255u)/256u,256>>>(x,y,len);
  check(cudaGetLastError());
}
__global__ void permute(const float* h,float* out,int n,int q) {
  const int k=blockIdx.y, j=blockIdx.x;
  for (int p=threadIdx.x;p<q;p+=blockDim.x)
    out[(size_t(j)*gridDim.y+k)*q+p]=h[(size_t(k)*n+j)*q+p];
}
}

__global__ void cas_trial_density(const double* x,int n,size_t m,float* d) {
  const int j=blockIdx.x;
  x+=size_t(blockIdx.y)*n;
  d+=size_t(blockIdx.y)*m+triangle(j);
  for (int i=threadIdx.x;i<=j;i+=blockDim.x)
    d[i]=float(x[i]*x[j]*(i==j ? 1. : 2.));
}
