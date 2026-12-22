// SPDX-License-Identifier: GPL-3.0-or-later
// Diagnostic only. Include inside bagel::gpu after graph.cuh.
#pragma once
namespace guga_index {

// The input c is interleaved. One lane handles a scalar or aligned pair of
// roots. Inline the common 0/1-link rows. Longer rows retain their CSR span.
// The direction bit is unnecessary for the symmetric generator S_A.
__global__ void make_heads(int rp,const unsigned* off,const unsigned* links,unsigned* heads) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if (r>=rp) return;
  const unsigned begin=off[r],len=off[r+1]-begin;
  // 25-bit offset, six-bit length. The last length code selects the exact
  // upper bound from off, so no assumption about path multiplicity is needed.
  heads[r]=len==0 ? 0 : len==1 ? links[begin]&~guga::reverse_bit :
           guga::reverse_bit|(min(len-2,63u)<<25)|begin;
}

template<int Count>
__global__ void project(int rp,const unsigned* __restrict__ heads,const unsigned* __restrict__ off,
                        const unsigned* __restrict__ links,const double* __restrict__ lut,
                        const double* __restrict__ c,double* __restrict__ out) {
  using B=ci_sigma::Batch<Count>;
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rp*B::width) return;
  const int r=i/B::width,lane=i%B::width;
  const unsigned head=heads[r];
  double2 sum={0.,0.};
  if (head&guga::reverse_bit) {
    const unsigned start=head&((1u<<25)-1),delta=(head>>25)&63;
    const unsigned end=delta==63 ? off[r+1] : start+delta+2;
    #pragma unroll 2
    for (unsigned k=start;k<end;++k) {
      const unsigned code=links[k];
      B::add(sum,guga::value(code,lut),c,B::width*(code&guga::column_mask)+lane);
    }
  } else if (head) {
    B::add(sum,guga::value(head,lut),c,B::width*(head&guga::column_mask)+lane);
  }
  if constexpr (B::paired) reinterpret_cast<double2*>(out)[i]=sum;
  else out[i]=sum.x;
}

// Precompute the complete W row in the low bits. If the pair panel or LUT
// is too large, spill the high LUT bits only. Neither mode needs a second
// load to form the W address, regardless of the runtime root count.
template<bool Wide>
__global__ void pack(unsigned nnz,int rows,const unsigned* index,const unsigned char* pair,
                     unsigned* packed,unsigned char* high) {
  constexpr unsigned shift=Wide ? 25 : 22;
  const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=nnz) return;
  const unsigned j=(index[k]&guga::column_mask)+pair[k]*rows,id=(index[k]>>18)&8191;
  packed[k]=j|(id<<shift);
  if constexpr (Wide) high[k]=id>>(32-shift);
}

template<int Count,bool Wide>
__global__ void gather(int rows,int rp,const unsigned* __restrict__ ptr,
                       const unsigned* __restrict__ packed,const unsigned char* __restrict__ high,
                       const double* __restrict__ lut,const double* __restrict__ w,
                       double* __restrict__ dst) {
  using B=ci_sigma::Batch<Count>;
  constexpr int group=B::width==1 ? 1 : B::width==2 ? 2 : B::width<=4 ? 4 : 8;
  constexpr unsigned shift=Wide ? 25 : 22,mask=(1u<<shift)-1;
  const int r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if (r>=rows) return;
  const int lane=threadIdx.x%32,root=lane%group;
  double2 sum={0.,0.};
  if (root<B::width) {
    const unsigned end=ptr[r+1];
    unsigned k=ptr[r]+lane/group;
    // Expose independent addresses for four strided loads at a time.
    constexpr int stride=32/group;
    for (;k+3*stride<end;k+=4*stride) {
      unsigned code[4],id[4];
      #pragma unroll
      for (int t=0;t<4;++t) {
        code[t]=packed[k+t*stride];
        id[t]=code[t]>>shift;
        if constexpr (Wide) id[t]|=unsigned(high[k+t*stride])<<(32-shift);
      }
      #pragma unroll
      for (int t=0;t<4;++t)
        B::add(sum,lut[id[t]],w,B::width*(code[t]&mask)+root);
    }
    #pragma unroll 3
    for (;k<end;k+=stride) {
      const unsigned code=packed[k];
      unsigned id=code>>shift;
      if constexpr (Wide) id|=unsigned(high[k])<<(32-shift);
      B::add(sum,lut[id],w,B::width*(code&mask)+root);
    }
  }
  #pragma unroll
  for (int step=16;step>=group;step/=2) {
    sum.x+=__shfl_down_sync(0xffffffffu,sum.x,step);
    if constexpr (B::paired) sum.y+=__shfl_down_sync(0xffffffffu,sum.y,step);
  }
  if (lane<B::width) {
    const int state=B::paired ? 2*root : root;
    const double* one=w+(rp+r)*Count;
    dst[r+state*rows]=sum.x+one[state];
    if constexpr (B::paired) dst[r+(state+1)*rows]=sum.y+one[state+1];
  }
}
}  // namespace guga_index

struct IndexTrial {
  Buffer<unsigned> heads,packed;
  Buffer<unsigned char> high;
  bool wide=false;

  template<class Op>
  void setup(Op& op,bool inplace=false) {
    const auto& g=op.graph;
    if (op.rp>(1<<25) || g.lut.count>8192 || g.links.count>(1u<<25))
      throw runtime_error("GUGA trial index overflow");
    heads.resize(op.rp);
    guga_index::make_heads<<<(op.rp+255)/256,256>>>(op.rp,g.off.p,g.links.p,heads.p);
    check(cudaGetLastError());
    wide=op.rp>(1<<22) || g.lut.count>1024;
    if (!inplace) packed.resize(g.index.count);
    auto* dest=inplace ? g.index.p : packed.p;
    if (wide) {
      if (!inplace) high.resize(g.index.count);
      guga_index::pack<true><<<(g.index.count+255)/256,256>>>(
          g.index.count,op.rows,g.index.p,g.pair.p,dest,inplace ? g.pair.p : high.p);
    } else {
      guga_index::pack<false><<<(g.index.count+255)/256,256>>>(
          g.index.count,op.rows,g.index.p,g.pair.p,dest,nullptr);
      if (inplace) op.graph.pair.clear();
    }
    check(cudaGetLastError());
  }

  template<int Count,class Op>
  void prepare(Op& op,const double* interleaved_input) {
    const auto& g=op.graph;
    constexpr int width=ci_sigma::Batch<Count>::width;
    guga_index::project<Count><<<(op.rp*width+255)/256,256>>>(
        op.rp,heads.p,g.off.p,g.links.p,g.lut.p,interleaved_input,op.b());
    check(cudaGetLastError());
  }

  template<int Count,class Op>
  void reduce(Op& op,double* dst) {
    const auto& g=op.graph;
    const auto* addr=packed.p ? packed.p : g.index.p;
    if (wide)
      guga_index::gather<Count,true><<<(op.rows+3)/4,128>>>(
          op.rows,op.rp,g.ptr.p,addr,high.p ? high.p : g.pair.p,g.lut.p,op.w(),dst);
    else
      guga_index::gather<Count,false><<<(op.rows+3)/4,128>>>(
          op.rows,op.rp,g.ptr.p,addr,nullptr,g.lut.p,op.w(),dst);
    check(cudaGetLastError());
  }
};
