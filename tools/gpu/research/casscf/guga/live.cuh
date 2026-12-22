// SPDX-License-Identifier: GPL-3.0-or-later
// Diagnostic only. Included in bagel::gpu after graph.cuh.
#pragma once
namespace guga_live {
// S_a is real symmetric. If row i is empty, both (S_a c)_i and
// the use of W_ia in S_a W_a vanish. Keep original pair order.
__global__ void list(int rows,int p,const unsigned* off,unsigned char* active,unsigned char* lengths) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rows) return;
  int l=0;
  for (int a=1,d=2,step=3;a<p;++a) {
    if (a==d) { d+=step++; continue; }
    const int r=i+a*rows;
    if (off[r]!=off[r+1]) active[i+rows*l++]=a;
  }
  lengths[i]=l;
}

template<int Width>
__global__ void multiply(int rows,int count,int p,const unsigned char* __restrict__ active,
                         const unsigned char* __restrict__ lengths,const double* __restrict__ b,
                         const double* __restrict__ c,const double* __restrict__ v,
                         const double* __restrict__ f,double* __restrict__ w) {
  const int row=blockIdx.x*blockDim.x+threadIdx.x,m=rows*count;
  if (row>=m) return;
  const int i=row/count,base=blockIdx.y*Width,len=lengths[i];
  if (base>=len) return;
  int col[Width];
  double sums[Width]={};
  #pragma unroll
  for (int j=0;j<Width;++j) col[j]=active[i+rows*min(base+j,len-1)];
  for (int k=0;k<len;++k) {
    const int a=active[i+rows*k];
    const double x=b[row+a*m];
    #pragma unroll
    for (int j=0;j<Width;++j) sums[j]+=x*v[a+p*col[j]];
  }
  #pragma unroll
  for (int j=0;j<Width;++j)
    if (base+j<len) w[row+col[j]*m]=.5*sums[j]+c[row]*f[i+rows*col[j]];
}
} // namespace guga_live

struct LiveTrial {
  Buffer<unsigned char> active,lengths;
  template<class Op>
  void setup(Op& op) {
    active.resize(op.off_pairs*op.rows);
    lengths.resize(op.rows);
    guga_live::list<<<(op.rows+127)/128,128>>>(op.rows,op.pairs,op.graph.off.p,active.p,lengths.p);
    check(cudaGetLastError());
  }
  static constexpr int width=8;
  template<int Width=width,class Op>
  void multiply(Op& op,int count,const double* input) {
    const int blocks=(op.rows*count+127)/128;
    guga_live::multiply<Width><<<dim3(blocks,(op.off_pairs+Width-1)/Width),128>>>(
        op.rows,count,op.pairs,active.p,lengths.p,op.b(),input,op.v.p,op.occupation.p,op.w());
    check(cudaGetLastError());
  }
};

// Integrated trial overwrites the original horizontal address buffers.
// Neither the Schur path nor the RDM needs the old horizontal order.
struct FastPolicy {
  IndexTrial index;
  LiveTrial live;
  template<class Op>
  void setup(Op& op) {
    const size_t before=device_traffic().live;
    index.setup(op,true);
    if (op.off_pairs) live.setup(op);
    op.graph.bytes=op.graph.bytes+device_traffic().live-before;
  }
  template<class Op>
  void multiply(Op& op,int count,const double* input) {
    live.multiply(op,count,input);
    ci_sigma::occupied_dot<<<(op.rows*count+127)/128,128>>>(
        op.rows,count,op.pairs,op.b(),op.occupation.p+op.rp,op.w());
  }
};
using FastSigma=GraphSigma<FastPolicy>;
