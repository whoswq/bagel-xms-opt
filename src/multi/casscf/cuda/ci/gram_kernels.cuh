// SPDX-License-Identifier: GPL-3.0-or-later
// Included in bagel::gpu. C[s] = A[s]^T B[s], packed column-major
// (k,m) and (k,n) inputs and (m,n) outputs, with arbitrary input strides.
namespace ci_gram {

// A warp accumulates one 8x8 outer product tile. Consecutive lanes load
// consecutive CSFs, so even the last columns of short panels coalesce.
template<bool symmetric>
__global__ void partial(int m,int n,int k,const double* a,size_t sa,
                        const double* b,size_t sb,double* parts,int chunk) {
  constexpr int tile=8;
  const int lane=threadIdx.x%32,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  const int mt=(m+tile-1)/tile;
  const int i0=(warp%mt)*tile,j0=(warp/mt)*tile;
  if (j0>=n || (symmetric && i0<j0)) return;
  const int first=blockIdx.y*chunk,last=min(k,first+chunk);
  a+=blockIdx.z*sa;
  b+=blockIdx.z*sb;
  double dot[tile][tile]={};
  for (int r=first+lane;r<last;r+=32) {
    double x[tile],y[tile];
#pragma unroll
    for (int i=0;i<tile;++i) {
      x[i]=i0+i<m ? a[r+(i0+i)*k] : 0.;
      y[i]=j0+i<n ? b[r+(j0+i)*k] : 0.;
    }
#pragma unroll
    for (int j=0;j<tile;++j)
#pragma unroll
      for (int i=0;i<tile;++i) dot[j][i]+=x[i]*y[j];
  }
  parts+=size_t(blockIdx.z*gridDim.y+blockIdx.y)*m*n;
#pragma unroll
  for (int j=0;j<tile;++j) {
    double val=0.;
#pragma unroll
    for (int i=0;i<tile;++i) {
      double t=dot[j][i];
#pragma unroll
      for (int d=16;d;d/=2) t+=__shfl_xor_sync(0xffffffff,t,d);
      if (lane==i) val=t;
    }
    if (lane<tile && i0+lane<m && j0+j<n) parts[i0+lane+(j0+j)*m]=val;
  }
}

// No floating-point atomics. The inter-warp reduction always consumes
// consecutive chunks in order and mirrors self-Grams exactly.
template<bool symmetric>
__global__ void finish(int m,int mn,int splits,const double* parts,double* out) {
  const int idx=blockIdx.x*blockDim.x+threadIdx.x;
  if (idx>=mn) return;
  int src=idx;
  if (symmetric && idx%m<idx/m) src=idx/m+(idx%m)*m;
  parts+=size_t(blockIdx.y)*mn*splits+src;
  double val=0.;
  for (int i=0;i<splits;++i) val+=parts[i*mn];
  out[size_t(blockIdx.y)*mn+idx]=val;
}
}  // namespace ci_gram
