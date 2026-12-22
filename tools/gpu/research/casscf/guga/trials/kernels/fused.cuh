// SPDX-License-Identifier: GPL-3.0-or-later
// Private implicit Hc diagnostic. Include after live.cuh inside bagel::gpu.
#pragma once

namespace guga_fused {

// The first strip consumes each active B just once for both the ordinary
// V contraction and the scalar G dot. Diagonal generators occur exclusively
// in the latter. Empty off-diagonal lists still need the diagonal part.
// The scalar reduction changes summation order but stays entirely in FP64.
template<int Width,bool First>
__global__ void strip(int rows,int count,int p,const unsigned char* __restrict__ active,
                      const unsigned char* __restrict__ lengths,const double* __restrict__ b,
                      const double* __restrict__ c,const double* __restrict__ v,
                      const double* __restrict__ f,const double* __restrict__ g,
                      double* __restrict__ w) {
  const int row=blockIdx.x*blockDim.x+threadIdx.x,m=rows*count;
  if (row>=m) return;
  const int i=row/count,base=First ? 0 : (blockIdx.y+1)*Width,len=lengths[i];
  double one=0.;
  if (base<len) {
    int col[Width];
    double sums[Width]={};
    #pragma unroll
    for (int j=0;j<Width;++j) col[j]=active[i+rows*min(base+j,len-1)];
    for (int k=0;k<len;++k) {
      const int a=active[i+rows*k];
      const double x=b[row+a*m];
      #pragma unroll
      for (int j=0;j<Width;++j) sums[j]+=x*v[a+p*col[j]];
      if constexpr (First) one+=x*g[i+rows*a];
    }
    #pragma unroll
    for (int j=0;j<Width;++j)
      if (base+j<len) w[row+col[j]*m]=.5*sums[j]+c[row]*f[i+rows*col[j]];
  }
  if constexpr (First) {
    for (int d=0,step=2;d<p;d+=step++) {
      one+=b[row+m*d]*g[i+rows*d];
      w[row+d*m]=0.;
    }
    w[row+p*m]=one;
  }
}

struct Policy : FastPolicy {
  bool fused=true;
  template<class Op>
  void multiply(Op& op,int count,const double* input) {
    const int blocks=(op.rows*count+127)/128;
    const auto* g=op.occupation.p+op.rp;
    if (!fused) {
      FastPolicy::multiply(op,count,input);
    } else {
      constexpr int width=LiveTrial::width;
      strip<width,true><<<blocks,128>>>(op.rows,count,op.pairs,live.active.p,live.lengths.p,
                                         op.b(),input,op.v.p,op.occupation.p,g,op.w());
      const int rest=(op.off_pairs-1)/width;
      if (rest>0)
        strip<width,false><<<dim3(blocks,rest),128>>>(op.rows,count,op.pairs,live.active.p,live.lengths.p,
                                                       op.b(),input,op.v.p,op.occupation.p,g,op.w());
    }
    check(cudaGetLastError());
  }
};
} // namespace guga_fused

using FusedSigma=GraphSigma<guga_fused::Policy>;
