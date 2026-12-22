// SPDX-License-Identifier: GPL-3.0-or-later
// Diagnostic only. Included inside bagel::gpu after sigma.cuh.
#pragma once
namespace guga {

constexpr unsigned column_mask=(1u<<18)-1,reverse_bit=1u<<31;
__device__ inline double value(unsigned link,const double* lut) {
  return lut[(link>>18)&8191];
}

struct Tables {
  const unsigned *csf,*base,*pattern,*off,*edge;
};
struct Pair {
  int p,q,pp,qq;  // orbital indices and ternary place values
};

// Emit the two orientations in the same order as csf_sigma::Operator.
// The spatial target is unique. Branches inside it are paths on the
// open-shell graph, shared by all occupations with the same segment.
template<bool Write>
__global__ void expand(int n,int rows,Tables t,const Pair* pair,unsigned* off,unsigned* links) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if (r>=rows) return;
  const int a=blockIdx.y,x=a*rows+r;
  const auto [p,q,pp,qq]=pair[a];
  const unsigned code=t.csf[r],s=code&4095,d=(code>>12)&4095;
  const int l=((s>>p)&1)+2*((d>>p)&1),h=((s>>q)&1)+2*((d>>q)&1);
  unsigned pos=Write ? off[x] : 0;
  if (p==q) {
    if (l) {
      if (Write) links[pos]=r|(l<<18);
      ++pos;
    }
  } else {
    const int before=__popc(s&((1<<p)-1)),mid=__popc(s&((1<<q)-(2<<p)));
    int occ=0;
    if (Write)
      for (int j=n-1;j>=0;--j) occ=3*occ+((s>>j)&1)+2*((d>>j)&1);
    for (int rev=0;rev<=1;++rev) {
      const int u=l-1+rev,v=h+1-rev;  // occupations to the right of E_pq
      if (u<0 || u>1 || v<1 || v>2) continue;
      const int k=__popc(s)+(rev ? 0 : 2*(u+1-v));
      const int key=((k+u)*2+v-1)*13*13*2+(before*13+mid)*2+rev;
      const unsigned row=t.pattern[key]+(code>>24);
      const unsigned begin=t.off[row],end=t.off[row+1];
      if (Write) {
        const unsigned start=t.base[occ+(rev ? pp-qq : qq-pp)];
        for (unsigned i=begin;i<end;++i) links[pos++]=(start+t.edge[i])|(rev ? reverse_bit : 0);
      } else pos+=end-begin;
    }
  }
  if (!Write) off[x]=pos;
}

// A second traversal order keeps the final gather warp-coalesced. Store
// one byte per pair number and reuse the vertical FP64 dictionary.
template<bool Write>
__global__ void horizontal(int rows,int pairs,const unsigned* off,const unsigned* links,
                           unsigned* ptr,unsigned* index,unsigned char* pair) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if (r>=rows) return;
  unsigned pos=Write ? ptr[r] : 0;
  for (int a=0;a<pairs;++a) {
    const int x=a*rows+r;
    if (Write) {
      for (unsigned i=off[x];i<off[x+1];++i,++pos) {
        index[pos]=links[i];
        pair[pos]=a;
      }
    } else pos+=off[x+1]-off[x];
  }
  if (!Write) ptr[r]=pos;
}

inline unsigned scan(Buffer<unsigned>& data) {
  const int len=int(data.count);
  check(cudaMemset(data.p+len-1,0,sizeof(unsigned)));
  size_t bytes=0;
  check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,data.p,data.p,len));
  Buffer<unsigned char> tmp(bytes);
  check(cub::DeviceScan::ExclusiveSum(tmp.p,bytes,data.p,data.p,len));
  unsigned count;
  check(cudaMemcpy(&count,data.p+len-1,sizeof(count),cudaMemcpyDeviceToHost));
  return count;
}

struct Graph {
  Buffer<unsigned> off,links,ptr,index;
  Buffer<unsigned char> pair;
  Buffer<double> lut;
  size_t bytes=0;

  void build(int n,int ne,int rows,size_t expected) {
    const size_t before=device_traffic().live;
    const Paths paths(n,ne);
    if (int(paths.csf.size())!=rows || rows>1<<18 || paths.lut.size()>8192)
      throw runtime_error("GUGA dimensions or dictionary overflow");
    const int pairs=n*(n+1)/2;
    {
      vector<Pair> list;
      for (int q=0,qq=1;q<n;++q,qq*=3)
        for (int p=0,pp=1;p<=q;++p,pp*=3) list.push_back({p,q,pp,qq});
      Buffer<Pair> specs;
      specs.upload(list);
      Buffer<unsigned> csf,base,pattern,offset,edge;
      csf.upload(paths.csf); base.upload(paths.base); pattern.upload(paths.pattern);
      offset.upload(paths.off); edge.upload(paths.edge);
      Tables t{csf.p,base.p,pattern.p,offset.p,edge.p};
      off.resize(rows*pairs+1);
      const dim3 grid((rows+127)/128,pairs);
      expand<false><<<grid,128>>>(n,rows,t,specs.p,off.p,nullptr);
      check(cudaGetLastError());
      const unsigned count=scan(off);
      if (!count || count!=expected) throw runtime_error("GUGA edge count mismatch");
      links.resize(count);
      expand<true><<<grid,128>>>(n,rows,t,specs.p,off.p,links.p);
      check(cudaGetLastError());
    }
    lut.upload(paths.lut);
    ptr.resize(rows+1);
    horizontal<false><<<(rows+127)/128,128>>>(rows,pairs,off.p,links.p,ptr.p,nullptr,nullptr);
    if (scan(ptr)!=links.count) throw runtime_error("GUGA row count mismatch");
    index.resize(links.count);
    pair.resize(links.count);
    horizontal<true><<<(rows+127)/128,128>>>(rows,pairs,off.p,links.p,ptr.p,index.p,pair.p);
    check(cudaGetLastError());
    bytes=device_traffic().live-before;
  }
};

// Use consecutive lanes for different roots of one link. The irregular
// gathers share cache sectors and the output is a contiguous GEMM panel.
template<int Count>
__global__ void project_batch(int rp,const unsigned* __restrict__ off,
                              const unsigned* __restrict__ links,const double* __restrict__ lut,
                              const double* __restrict__ c,double* __restrict__ out) {
  using B=ci_sigma::Batch<Count>;
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rp*B::width) return;
  const int row=i/B::width,lane=i%B::width;
  double2 sum={0.,0.};
  const unsigned end=off[row+1];
  #pragma unroll 2
  for (unsigned k=off[row];k<end;++k) {
    const auto code=links[k];
    B::add(sum,value(code,lut),c,B::width*(code&column_mask)+lane);
  }
  if constexpr (B::paired) reinterpret_cast<double2*>(out)[i]=sum;
  else out[i]=sum.x;
}

// S_A c for Schur and E_pq c for the RDM Gram share the same packed graph.
template<bool Ordered>
__global__ void project(int rows,int n,const unsigned* __restrict__ off,
                        const unsigned* __restrict__ links,const double* __restrict__ lut,
                        const double* __restrict__ c,double* __restrict__ out) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if (r>=rows) return;
  const int a=blockIdx.y,root=blockIdx.z,row=a*rows+r;
  double x=0.,y=0.;
  const unsigned end=off[row+1];
  #pragma unroll 2
  for (unsigned i=off[row];i<end;++i) {
    const unsigned code=links[i];
    const double v=value(code,lut),u=c[root*rows+(code&column_mask)];
    if (Ordered && (code&reverse_bit)) y+=v*u;
    else x+=v*u;
  }
  if constexpr (Ordered) {
    const int q=int(sqrtf(.25f+2.f*a)-.5f),p=a-q*(q+1)/2;
    out+=root*n*n*rows+r;
    out[(p+n*q)*rows]=x;
    if (p!=q) out[(q+n*p)*rows]=y;
  } else out[row+root*rows*(n*(n+1)/2)]=x;
}

template<int Count>
__global__ void gather(int rows,int rp,const unsigned* __restrict__ ptr,
                       const unsigned* __restrict__ index,const unsigned char* __restrict__ pair,
                       const double* __restrict__ lut,const double* __restrict__ w,double* out) {
  using B=ci_sigma::Batch<Count>;
  constexpr int group=B::width==1 ? 1 : B::width==2 ? 2 : B::width<=4 ? 4 : 8;
  const int r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if (r>=rows) return;
  const int lane=threadIdx.x%32,root=lane%group;
  double2 sum={0.,0.};
  if (root<B::width) {
    const unsigned end=ptr[r+1];
    #pragma unroll 4
    for (unsigned k=ptr[r]+lane/group;k<end;k+=32/group) {
      const unsigned code=index[k],j=(code&column_mask)+pair[k]*rows;
      B::add(sum,value(code,lut),w,B::width*j+root);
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
    out[r+state*rows]=sum.x+one[state];
    if constexpr (B::paired) out[r+(state+1)*rows]=sum.y+one[state+1];
  }
}

__device__ inline double occupation(int row,const unsigned* off,const unsigned* links) {
  return off[row]==off[row+1] ? 0. : double(links[off[row]]>>18);
}

// Distinct off-diagonal orbital pairs always change distinct spatial
// occupations. Only the self links have cross terms on the diagonal.
template<int Bits=0>
__global__ void diag(int rows,int pairs,const unsigned* ptr,const unsigned* index,
                     const unsigned char* pair,const double* lut,const unsigned* off,
                     const unsigned* links,const double* h,const double* v,double* out) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if (r>=rows) return;
  double x=0.;
  for (unsigned k=ptr[r];k<ptr[r+1];++k) {
    const auto code=index[k];
    int a;
    unsigned col,id;
    if constexpr (Bits==0) {
      a=pair[k]; col=code&column_mask; id=(code>>18)&8191;
    } else {
      const unsigned pos=code&((1u<<Bits)-1);
      a=pos/rows; col=pos%rows; id=code>>Bits;
      if constexpr (Bits==25) id|=unsigned(pair[k])<<7;
    }
    const double u=lut[id];
    x+=.5*u*u*v[a*pairs+a];
    if (col==r) {
      x+=u*h[a];
      for (int d=0,step=2;d<a;d+=step++) x+=u*v[a*pairs+d]*occupation(d*rows+r,off,links);
    }
  }
  out[r]=x;
}

__global__ void terms(int rows,int p,const unsigned* off,const unsigned* links,
                      const double* h,const double* v,double* f,double* g) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x,a=blockIdx.y;
  if (i>=rows) return;
  double left=0.,right=h[a];
  for (int d=0,step=2;d<p;d+=step++) {
    const double occ=occupation(d*rows+i,off,links);
    left+=.5*occ*v[d+p*a];
    right+=.5*occ*v[a+p*d];
  }
  f[i+a*rows]=left;
  g[i+a*rows]=right;
}
} // namespace guga

// Private substitute for the implicit operator in the diagnostic executable.
// No change to the production dispatch or to the CPU determinant interface.
struct OriginalGraph {};
template<class Policy>
struct GraphSigma : CasCiSigma {
  static constexpr bool optimize=!std::is_same_v<Policy,OriginalGraph>;
  Policy policy;
  guga::Graph graph;
  int n=0;
  void setup_graph(int norb,int ne,int m,int roots,size_t nnz,size_t budget,const plan::CiPlan& cfg) {
    if (roots<1 || roots>8) throw runtime_error("GUGA diagnostic supports 1..8 roots");
    graph.build(norb,ne,m,nnz);
    n=norb;
    rows=m;
    pairs=n*(n+1)/2;
    rp=m*pairs;
    capacity=roots;
    sparse.setup(rows,pairs,nnz);
    h.resize(pairs);
    v.resize(pairs*(pairs+1));
    trials.resize(std::max(m*roots,pairs*(pairs+1)));
    const size_t size=size_t(rp)*roots;
    panels.resize(size+(size%2)+size_t(rp+rows)*roots);
    if (sparse.specialize && sparse.parallel && 2*size_t(rp)*sizeof(double)<=budget &&
        plan::valid_rate(cfg.device.fp64) &&
        2.*rp*pairs/cfg.device.fp64>10000.*plan::launch_margin(cfg.device))
      off_pairs=pairs-n;
    if constexpr (optimize) policy.setup(*this);
  }

  template<bool Ordered>
  void project(int count,const double* c,double* out) const {
    guga::project<Ordered><<<dim3((rows+127)/128,pairs,count),128>>>(
      rows,n,graph.off.p,graph.links.p,graph.lut.p,c,out);
    check(cudaGetLastError());
  }
  void prepare(int count,const double* c,double* out) const {
    project<false>(count,c,out);
  }
  void ordered(int count,const double* c,double* out) const {
    project<true>(count,c,out);
  }
  template<int Bits>
  void diagonal_impl(double* dst) const {
    guga::diag<Bits><<<(rows+127)/128,128>>>(rows,pairs,graph.ptr.p,graph.index.p,graph.pair.p,
                                       graph.lut.p,graph.off.p,graph.links.p,h.p,v.p,dst);
    check(cudaGetLastError());
  }
  void diagonal(double* dst) const {
    if constexpr (optimize) {
      if (policy.index.wide) diagonal_impl<25>(dst);
      else diagonal_impl<22>(dst);
    } else diagonal_impl<0>(dst);
  }
  template<int Count>
  void action(cublasHandle_t blas,const double* input,double* out,bool compact,
              const double* dh=nullptr,const double* dv=nullptr) {
    if (dh) {
      ci_sigma::pack_derivative<Count><<<(std::max(rp*Count,pairs*(pairs+1))+255)/256,256>>>(
          rp,pairs,input,dh,dv,b(),trials.p);
      sparse.multiply(blas,rows*Count,pairs,b(),trials.p,w());
    } else {
      if (Count>1) {
        ci_sigma::pack_trials<<<dim3((rows+255)/256,Count),256>>>(rows,Count,input,trials.p);
        input=trials.p;
      }
      constexpr int width=ci_sigma::Batch<Count>::width;
      if constexpr (optimize) policy.index.template prepare<Count>(*this,input);
      else guga::project_batch<Count><<<(rp*width+255)/256,256>>>(rp,graph.off.p,graph.links.p,
                                                              graph.lut.p,input,b());
      if (compact) {
        if (refresh) {
          guga::terms<<<dim3((rows+127)/128,pairs),128>>>(rows,pairs,graph.off.p,graph.links.p,
                                                          h.p,v.p,occupation.p,occupation.p+rp);
          refresh=false;
        }
        if constexpr (optimize) policy.multiply(*this,Count,input);
        else occupied(Count,input);
      } else sparse.multiply(blas,rows*Count,pairs,b(),v.p,w());
    }
    if constexpr (optimize) policy.index.template reduce<Count>(*this,out);
    else guga::gather<Count><<<(rows+3)/4,128>>>(rows,rp,graph.ptr.p,graph.index.p,graph.pair.p,
                                           graph.lut.p,w(),out);
    check(cudaGetLastError());
  }
  void apply(cublasHandle_t blas,int nvec,const double* c,double* out,bool compact=false,
             const double* dh=nullptr,const double* dv=nullptr) {
    while (nvec>0) {
      const int k=std::min(capacity,nvec);
      switch (k) {
#define GUGA_WIDTH(L) case L: action<L>(blas,c,out,compact,dh,dv); break
        GUGA_WIDTH(1); GUGA_WIDTH(2); GUGA_WIDTH(3); GUGA_WIDTH(4);
        GUGA_WIDTH(5); GUGA_WIDTH(6); GUGA_WIDTH(7); GUGA_WIDTH(8);
#undef GUGA_WIDTH
      }
      c+=k*(dh ? rp : rows);
      out+=k*rows;
      nvec-=k;
    }
  }
  void apply_prepared(cublasHandle_t blas,int count,const double* ref,
                      const double* dh,const double* dv,double* out) {
    apply(blas,count,ref,out,false,dh,dv);
  }
};
using GugaSigma=GraphSigma<OriginalGraph>;
