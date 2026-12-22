// SPDX-License-Identifier: GPL-3.0-or-later
// Private multiplication schedules. Keep B, W, graph columns and gather in
// original CSF order. Only redistribute which CUDA thread owns a row.
#pragma once
namespace guga_group {
template<int Width>
__global__ void grouped(int rows,int count,int p,const int* __restrict__ order,
                        const unsigned char* __restrict__ active,const unsigned char* __restrict__ lengths,
                        const double* __restrict__ b,const double* __restrict__ c,
                        const double* __restrict__ v,const double* __restrict__ f,double* __restrict__ w) {
  const int t=blockIdx.x*blockDim.x+threadIdx.x,m=rows*count;
  if (t>=m) return;
  const int sorted=t/count,i=order[sorted],row=t+(i-sorted)*count,base=blockIdx.y*Width,len=lengths[i];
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

struct Policy : FastPolicy {
  Buffer<int> order;
  int width=8;
  bool sort=true;
  template<class Op>
  void setup(Op& op) {
    FastPolicy::setup(op);
    if (!op.off_pairs || !sort) return;
    vector<int> perm(op.rows);
    vector<unsigned char> lengths(op.rows);
    live.lengths.download(lengths.data(),op.rows);
    std::iota(perm.begin(),perm.end(),0);
    constexpr int tile=1024;
    for (int i=0;i<op.rows;i+=tile)
      std::stable_sort(perm.begin()+i,perm.begin()+std::min(i+tile,op.rows),
                       [&](int a,int b){return lengths[a]<lengths[b];});
    order.upload(perm);
    op.graph.bytes+=order.count*sizeof(int);
  }
  template<int Width,class Op>
  void product(Op& op,int count,const double* input) {
    if (sort) {
      const int blocks=(op.rows*count+127)/128;
      grouped<Width><<<dim3(blocks,(op.off_pairs+Width-1)/Width),128>>>(
          op.rows,count,op.pairs,order.p,live.active.p,live.lengths.p,op.b(),input,
          op.v.p,op.occupation.p,op.w());
    } else live.multiply<Width>(op,count,input);
    check(cudaGetLastError());
  }
  template<class Op>
  void multiply(Op& op,int count,const double* input) {
    switch (width) {
      case 5: product<5>(op,count,input); break;
      case 6: product<6>(op,count,input); break;
      case 8: product<8>(op,count,input); break;
      default: throw runtime_error("Unknown GUGA strip width");
    }
    ci_sigma::occupied_dot<<<(op.rows*count+127)/128,128>>>(
        op.rows,count,op.pairs,op.b(),op.occupation.p+op.rp,op.w());
    check(cudaGetLastError());
  }
};
} // namespace guga_group

using GroupSigma=GraphSigma<guga_group::Policy>;
