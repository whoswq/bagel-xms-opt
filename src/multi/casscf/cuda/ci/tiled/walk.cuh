// SPDX-License-Identifier: GPL-3.0-or-later
// Store only spin templates. Each tile reconstructs its own
// E_pq rows twice, with S_a^T applied by FP64 scatter after the local GEMM.
#pragma once
#include "../paths.h"
#include "schedule.h"
#include <climits>
#include <cstdio>
#include <src/util/cuda/resources.h>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/ozaki.cuh>
#include "gram.cuh"

namespace tiled {
using namespace bagel::gpu;
using Paths=guga::PathSet<16>;
struct Pair { int p,q,delta; };
struct Tables {
  const uint64_t* csf;
  const unsigned *spatial,*base,*pattern,*off,*edge;
  const double* lut;
  const Pair* pair;
};

static __global__ void occupations(int m,const uint64_t* csf,unsigned* spatial) {
  const int i=blockDim.x*blockIdx.x+threadIdx.x;
  if (i>=m) return;
  const unsigned sd=csf[i];
  unsigned x=0;
  #pragma unroll
  for (int j=15;j>=0;--j) x=3*x+((sd>>j)&1)+2*((sd>>(16+j))&1);
  spatial[i]=x;
}

enum class Action { project, scatter, ordered, squares };

struct Links { unsigned base,first,last; };

// For p<q, rev selects the row of E_qp. The small column stored in
// each edge is relative to the occupation block identified by base.
__device__ inline Links row_links(const Tables& t,int rev,int l,int h,int k0,
                                   int before,int mid,unsigned path,unsigned occ,int delta) {
  const int u=l-1+rev,v=h+1-rev;
  if (u<0 || u>1 || v<1 || v>2) return {};
  const int k=k0+(rev ? 0 : 2*(u+1-v));
  const int key=((((k+u)*2+v-1)*17+before)*17+mid)*2+rev;
  const unsigned row=t.pattern[key]+path;
  return {t.base[rev ? occ-delta : occ+delta],t.off[row],t.off[row+1]};
}

// Ordered E_pq with p!=q. For p==q the action is just the occupation.
__device__ inline Links links(const Tables& t,int r,int p,int q) {
  const int a=min(p,q),b=max(p,q);
  const uint64_t code=t.csf[r];
  const unsigned s=code&65535,d=(code>>16)&65535;
  const int l=((s>>a)&1)+2*((d>>a)&1),h=((s>>b)&1)+2*((d>>b)&1);
  const int before=__popc(s&((1u<<a)-1)),mid=__popc(s&((1u<<b)-(2u<<a)));
  return row_links(t,p>q,l,h,__popc(s),before,mid,unsigned(code>>32),
                   t.spatial[r],t.pair[a+b*(b+1)/2].delta);
}

template<Action mode,class Src=double,class Dst=double>
static __global__ void walk(Tables t,int n,int start,int len,const Src* in,Dst* out) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=len) return;
  const int r=i+start,a=blockIdx.y,at=a*len+i;
  const auto [p,q,delta]=t.pair[a];
  const uint64_t code=t.csf[r];
  const unsigned s=code&65535,d=(code>>16)&65535;
  const int l=((s>>p)&1)+2*((d>>p)&1),h=((s>>q)&1)+2*((d>>q)&1);
  double value[2]={};
  if (p==q) {
    if constexpr (mode==Action::scatter) {
      if (l) atomicAdd(out+r,l*in[at]);
    } else if constexpr (mode==Action::squares) value[0]=l*l;
    else value[0]=l*in[r];
  } else {
    const int before=__popc(s&((1u<<p)-1)),mid=__popc(s&((1u<<q)-(2u<<p)));
    const unsigned occ=t.spatial[r];
    #pragma unroll
    for (int rev=0;rev<=1;++rev) {
      const auto [base,first,last]=row_links(t,rev,l,h,__popc(s),before,mid,unsigned(code>>32),occ,delta);
      for (unsigned j=first;j<last;++j) {
        const unsigned link=t.edge[j],col=base+(link&((1u<<Paths::bits)-1));
        const double w=t.lut[link>>Paths::bits];
        if constexpr (mode==Action::scatter) atomicAdd(out+col,w*in[at]);
        else if constexpr (mode==Action::squares) value[rev]+=w*w;
        else value[rev]+=w*in[col];
      }
    }
  }
  if constexpr (mode==Action::ordered) {
    out[i+(p+n*q)*len]=value[0];
    if (p!=q) out[i+(q+n*p)*len]=value[1];
  } else if constexpr (mode!=Action::scatter) out[at]=value[0]+value[1];
}

// Distinct off-diagonal pairs always have distinct target occupancies.
// Only the occupation generators have mutual cross terms on the diagonal.
static __global__ void diag(int len,int pairs,const double* squares,const double* hv,double* out) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=len) return;
  double y=0.;
  for (int a=0;a<pairs;++a) y+=.5*squares[i+a*len]*hv[(pairs+1)*a];
  for (int a=0,j=2;a<pairs;a+=j++) {
    const double x=sqrt(squares[i+a*len]);
    y+=x*hv[pairs*pairs+a]*.5;
    for (int b=0,k=2;b<a;b+=k++) y+=x*sqrt(squares[i+b*len])*hv[a+b*pairs];
  }
  out[i]=y;
}

static __global__ void trial_add(int n,const float* x,double* y) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<n) y[i]+=double(x[i]);
}

// Shared by the CI solver and the higher-density contractions. Occupation
// and spin tables are independent of the molecular orbitals.
struct Graph {
  int n,m,p;
  Buffer<uint64_t> csf;
  Buffer<unsigned> spatial,base,pattern,off,edge;
  Buffer<Pair> spec;
  Buffer<> lut;
  Tables t{};

  static size_t bytes(int n,const Paths& paths) {
    return sizeof(Pair)*n*(n+1)/2 + 12*paths.csf.size()
        + 4*(paths.base.size()+paths.pattern.size()+paths.off.size()+paths.edge.size())
        + 8*paths.lut.size();
  }
  Graph(int n_,const Paths& paths) : n(n_),m(paths.csf.size()),p(n*(n+1)/2) {
    if (n<2 || n>16 || m<1) throw runtime_error("Invalid generator dimensions");
    vector<Pair> pairs;
    for (int q=0,qq=1;q<n;++q,qq*=3)
      for (int j=0,jj=1;j<=q;++j,jj*=3) pairs.push_back({j,q,qq-jj});
    spec.upload(pairs);
    csf.upload(paths.csf); base.upload(paths.base); pattern.upload(paths.pattern);
    off.upload(paths.off); edge.upload(paths.edge); lut.upload(paths.lut);
    spatial.resize(m);
    occupations<<<(m+255)/256,256>>>(m,csf.p,spatial.p);
    check(cudaGetLastError());
    t={csf.p,spatial.p,base.p,pattern.p,off.p,edge.p,lut.p,spec.p};
    std::printf("templates_bytes=%zu local_edges=%zu dictionary=%zu\n",
                bytes(n,paths),paths.edge.size(),paths.lut.size());
  }
};

struct Operator : Graph {
  Gram gram_route;
  int tile;
  Buffer<> hv,panel;
#ifdef BAGEL_GEMMUL8
  Buffer<unsigned char> scratch,right;
  bool packed=false;
  int moduli=13;
  bool guarded=false;
  // Full and tail panels have distinct timings and numerical audits.
  int route[2]={0,0};
  Buffer<> reference;

  auto multiply(cublasHandle_t blas,int len,double* b,double* out,bool reuse) {
    const double half=.5,zero=0.;
    return gemmul8::gemm<double>(blas,CUBLAS_OP_N,CUBLAS_OP_N,len,p+1,p,
           &half,b,len,hv.p,p,&zero,out,len,moduli,true,scratch.p,nullptr,right.p,
           false,true,false,reuse);
  }
  bool try_oz(cublasHandle_t blas,size_t reserve,int count,double fraction,bool screen=true) {
    guarded=gram_route.guarded=screen;
    gram_route.moduli=moduli=count;
    int device,major,minor;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
    check(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device));
    if (10*major+minor<75) return false;
    size_t work=0,cache=0;
    for (int len : {tile,m%tile}) {
      if (!len) continue;
      const auto sizes=multiply(blas,len,panel.p,panel.p+p*len,false);
      if (sizes.size()<3 || !(sizes[0]>0 && sizes[0]<1.e12 && sizes[2]>0 && sizes[2]<1.e12))
        throw runtime_error("Invalid GEMMul8 size");
      if (cache && cache!=size_t(sizes[2])) throw runtime_error("Inconsistent right operand");
      work=std::max(work,size_t(sizes[0]));
      cache=size_t(sizes[2]);
    }
    size_t free,total;
    check(cudaMemGetInfo(&free,&total));
    const auto room=MemoryBudget{free,total}.remaining(fraction,device_traffic().live);
    const size_t trial=guarded ? size_t(tile)*(p+1) : 0;
    work=std::max(work,ozaki::detail::validation_bytes);
    const size_t available=screen ? room : cold::device_room(room,device_traffic().live);
    if (reserve+work+cache+trial*sizeof(double)+(size_t(2)<<30)>available)
      return false;
    reference.resize(trial);
    scratch.resize(work); right.resize(cache);
    std::printf("ozaki_moduli=%d work=%zu cached=%zu\n",moduli,work,cache);
    return true;
  }
  void enable_oz(cublasHandle_t blas,size_t reserve) {
    if (!try_oz(blas,reserve,13,1.,false)) throw runtime_error("Insufficient Ozaki workspace");
  }
  bool product(cublasHandle_t blas,int len,double* b,double* w) {
    namespace probe=bagel::gpu::ozaki::detail;
    int& selected=route[len!=tile];
    if (selected<0) return false;
    cudaStream_t stream;
    check(cublasGetStream(blas,&stream));
    if (guarded && !probe::safe(stream,scratch.p,b,size_t(len)*p,hv.p,packed ? 0 : hv.count))
      return false;
    if (selected || !guarded) {
      multiply(blas,len,b,w,packed);
      packed=true;
      check(cudaGetLastError());
      return true;
    }
    probe::Event start,middle,end;
    const double half=.5,zero=0.;
    start.record(stream);
    multiply(blas,len,b,w,packed);
    packed=true;
    check(cudaGetLastError());
    middle.record(stream);
    check(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,len,p+1,p,&half,b,len,hv.p,p,&zero,reference.p,len));
    end.record(stream);
    const size_t size=size_t(len)*(p+1);
    const auto error=probe::validate(stream,scratch.p,size,reference.p,w);
    const double oz=middle.since(start),native=end.since(middle);
    selected=error.finite && error.error<=1.e-12*std::max(1.,error.scale) && oz>0 && oz<native ? 1 : -1;
    std::printf("  CUDA_CI_TILED_PRODUCT rows=%d moduli=%d ozaki_ms=%.6g fp64_ms=%.6g "
                "error=%.6g selected=%s\n",len,moduli,oz,native,error.error,selected>0 ? "ozaki" : "fp64");
    if (selected<0)
      check(cudaMemcpyAsync(w,reference.p,size*sizeof(double),cudaMemcpyDeviceToDevice,stream));
    return true;
  }
#endif
  Operator(int n_,int chunk,const Paths& paths,const vector<double>& ints)
    : Graph(n_,paths),tile(std::min(chunk,m)) {
    if (tile<1 || tile>INT_MAX/(2*p+1) || ints.size()!=size_t(p)*(p+1))
      throw runtime_error("Invalid tile or integral dimensions");
    panel.resize(size_t(tile)*(2*p+1));
    hv.upload(ints); // [V | 2h], normal-order correction already included
  }

  void diagonal(double* out) const {
    for (int r=0;r<m;r+=tile) {
      const int len=std::min(m-r,tile);
      walk<Action::squares><<<dim3((len+127)/128,p),128>>>(t,n,r,len,static_cast<const double*>(nullptr),panel.p);
      diag<<<(len+255)/256,256>>>(len,p,panel.p,hv.p,out+r);
      check(cudaGetLastError());
    }
  }

  Buffer<float> trial_hv;
  void prepare_trial(const vector<double>& ints) {
    vector<float> low(ints.begin(),ints.end());
    for (float x:low) if (!std::isfinite(x)) throw runtime_error("FP32 integral overflow");
    trial_hv.upload(low);
  }

  void apply(cublasHandle_t blas,const double* c,double* out,bool audit=true,int sample_tiles=0,bool trial=false) {
    const double half=.5,zero=0.;
    // Initialize all rows before the first scatter. Add B h to the
    // current slice without overwriting earlier scatter contributions.
    check(cudaMemsetAsync(out,0,m*sizeof(double)));
    for (int r=0;r<m && (!sample_tiles || r<sample_tiles*tile);r+=tile) {
      const int len=std::min(m-r,tile);
      double* b=panel.p;
      double* w=b+p*len;
      const dim3 grid((len+127)/128,p);
      if (trial && !audit && trial_hv.p) {
        // Only search directions take this path. The CSF vector, graph
        // coefficients, scatter accumulation and subspace stay FP64.
        auto* x=reinterpret_cast<float*>(b);
        auto* y=x+p*len;
        walk<Action::project><<<grid,128>>>(t,n,r,len,c,x);
        const float a=.5f,z=0.f;
        check(cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,len,p+1,p,&a,
              x,CUDA_R_32F,len,trial_hv.p,CUDA_R_32F,p,&z,y,CUDA_R_32F,len,
              CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
        trial_add<<<(len+255)/256,256>>>(len,y+p*len,out+r);
        walk<Action::scatter><<<grid,128>>>(t,n,r,len,y,out);
        check(cudaGetLastError());
        continue;
      }
      walk<Action::project><<<grid,128>>>(t,n,r,len,c,b);
      check(cudaGetLastError());
#ifdef BAGEL_GEMMUL8
      if (audit || !scratch.p || !product(blas,len,b,w))
#endif
        check(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,len,p+1,p,&half,b,len,hv.p,p,&zero,w,len));
      const double one=1.;
      check(cublasDaxpy(blas,len,&one,w+p*len,1,out+r,1));
      walk<Action::scatter><<<grid,128>>>(t,n,r,len,w,out);
      check(cudaGetLastError());
    }
  }

  // Complete ordered projections for one-/two-body RDM assembly.
  void densities(cublasHandle_t blas,const double* c,double* one,double* gram,int mode=Gram::dense) {
    const double alpha=1.;
    void* workspace=nullptr;
    size_t bytes=0;
#ifdef BAGEL_GEMMUL8
    workspace=scratch.p;
    bytes=scratch.count;
#endif
    for (int r=0;r<m;r+=tile) {
      const int len=std::min(m-r,tile),k=n*n;
      const double beta=r ? 1. : 0.;
      walk<Action::ordered><<<dim3((len+127)/128,p),128>>>(t,n,r,len,c,panel.p);
      check(cudaGetLastError());
      check(cublasDgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,k,1,len,&alpha,panel.p,len,c+r,len,&beta,one,k));
      gram_route.add(blas,mode,k,len,panel.p,gram,!r,r+len==m,workspace,bytes,m%tile);
    }
  }
};
} // namespace tiled
