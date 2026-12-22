// SPDX-License-Identifier: GPL-3.0-or-later
// Diagnostic. Store only spin templates. Each tile reconstructs its own
// E_pq rows twice, with S_a^T applied by FP64 scatter after the local GEMM.
#pragma once
#include "../paths.h"
#include "schedule.h"
#include <src/util/cuda/runtime.cuh>
#ifdef BAGEL_GEMMUL8
#include <gemmul8.hpp>
#endif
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

__global__ void occupations(int m,const uint64_t* csf,unsigned* spatial) {
  const int i=blockDim.x*blockIdx.x+threadIdx.x;
  if (i>=m) return;
  const unsigned sd=csf[i];
  unsigned x=0;
  #pragma unroll
  for (int j=15;j>=0;--j) x=3*x+((sd>>j)&1)+2*((sd>>(16+j))&1);
  spatial[i]=x;
}

enum class Action { project, scatter, ordered, squares };

template<Action mode,class Src=double,class Dst=double>
__global__ void walk(Tables t,int n,int start,int len,const Src* in,Dst* out) {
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
      const int u=l-1+rev,v=h+1-rev;
      if (u<0 || u>1 || v<1 || v>2) continue;
      const int k=__popc(s)+(rev ? 0 : 2*(u+1-v));
      const int key=((((k+u)*2+v-1)*17+before)*17+mid)*2+rev;
      const unsigned row=t.pattern[key]+unsigned(code>>32);
      const unsigned first=t.off[row],last=t.off[row+1];
      const unsigned base=t.base[rev ? occ-delta : occ+delta];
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
__global__ void diag(int len,int pairs,const double* squares,const double* hv,double* out) {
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

__global__ void trial_add(int n,const float* x,double* y) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<n) y[i]+=double(x[i]);
}

struct Operator {
  Gram gram_route;
  int n,m,p,tile;
  Buffer<uint64_t> csf;
  Buffer<unsigned> spatial,base,pattern,off,edge;
  Buffer<Pair> spec;
  Buffer<> lut,hv,panel;
#ifdef BAGEL_GEMMUL8
  Buffer<unsigned char> scratch,right;
  bool packed=false;

  auto multiply(cublasHandle_t blas,int len,double* b,double* out,bool reuse) {
    const double half=.5,zero=0.;
    return gemmul8::gemm<double>(blas,CUBLAS_OP_N,CUBLAS_OP_N,len,p+1,p,
           &half,b,len,hv.p,p,&zero,out,len,13,true,scratch.p,nullptr,right.p,
           false,true,false,reuse);
  }
  void enable_oz(cublasHandle_t blas,size_t reserve) {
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
    if (reserve+work+cache+(size_t(2)<<30)>cold::device_room(free,device_traffic().live))
      throw runtime_error("Insufficient Ozaki workspace");
    scratch.resize(work); right.resize(cache);
    std::printf("ozaki_moduli=13 work=%zu cached=%zu\n",work,cache);
  }
#endif
  Tables t{};
  Operator(int n_,int chunk,const Paths& paths,const vector<double>& ints)
    : n(n_),m(paths.csf.size()),p(n*(n+1)/2),tile(std::min(chunk,m)) {
    if (tile<1 || tile>INT_MAX/(2*p+1) || ints.size()!=size_t(p)*(p+1))
      throw runtime_error("Invalid tile or integral dimensions");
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
                device_traffic().live,paths.edge.size(),paths.lut.size());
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
      if (!audit && scratch.p) {
        multiply(blas,len,b,w,packed);
        packed=true;
        check(cudaGetLastError());
      } else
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
