// SPDX-License-Identifier: GPL-3.0-or-later
// Included in bagel::gpu after the one-excitation CSR definitions.
#pragma once
namespace ci_matrix {
using ci_sigma::Csr;
#include "spmm.cuh"

// Count paths from i to j through one or two generators. The two prefix
// sums give the number of reachable CSFs and the number of contributions.
__device__ inline uint2 scan(uint2 a,uint2* warp) {
  const int lane=threadIdx.x%32,w=threadIdx.x/32;
  for(int i=1;i<32;i*=2) {
    uint32_t u=__shfl_up_sync(~0u,a.x,i),v=__shfl_up_sync(~0u,a.y,i);
    if(lane>=i) {a.x+=u; a.y+=v;}
  }
  if(lane==31) warp[w]=a;
  __syncthreads();
  if(!w) {
    uint2 b=lane<8?warp[lane]:make_uint2(0,0);
    for(int i=1;i<8;i*=2) {
      uint32_t u=__shfl_up_sync(~0u,b.x,i),v=__shfl_up_sync(~0u,b.y,i);
      if(lane>=i) {b.x+=u; b.y+=v;}
    }
    if(lane<8) warp[lane]=b;
  }
  __syncthreads();
  if(w) {a.x+=warp[w-1].x; a.y+=warp[w-1].y;}
  __syncthreads();
  return a;
}

__global__ void prefix(int n,uint2* row) {
  __shared__ uint2 partial[8];
  uint2 base={0,0};
  for(int start=0;start<n;start+=256) {
    const int k=start+threadIdx.x;
    uint2 a=k<n?row[k]:make_uint2(0,0);
    uint2 b=scan(a,partial);
    if(k<n) row[k]=make_uint2(base.x+b.x-a.x,base.y+b.y-a.y);
    base.x+=partial[7].x; base.y+=partial[7].y;
    __syncthreads();
  }
  if(!threadIdx.x) row[n]=base;
}

struct Plan {
  uint2* row;
  uint32_t* pos;
  uint16_t *col,*integral;
  double* factor;
};

template<bool Fill>
__global__ void paths(int n,int pairs,Csr s,Plan dest) {
  extern __shared__ uint32_t counts[];
  __shared__ uint2 partial[8];
  const int t=threadIdx.x,i=blockIdx.x;
  const unsigned begin=s.off[i],end=s.off[i+1];
  for(int j=t;j<n;j+=256) counts[j]=0;
  __syncthreads();
  for(unsigned k=begin+t/32;k<end;k+=8) {
    const unsigned mid=s.col[k]%n;
    if (t%32==0) atomicAdd(counts+mid,1u);
    for(unsigned a=s.off[mid]+t%32;a<s.off[mid+1];a+=32)
      atomicAdd(counts+(s.col[a]%n),1u);
  }
  __syncthreads();
  uint2 base=Fill?dest.row[i]:make_uint2(0,0);
  for(int first=0;first<n;first+=256) {
    int j=first+t;
    unsigned cnt=j<n?counts[j]:0;
    const uint2 inc=scan(make_uint2(cnt!=0,cnt),partial);
    if(Fill && cnt) {
      const unsigned idx=base.x+inc.x-1;
      dest.col[idx]=j;
      counts[j]=dest.pos[idx]=base.y+inc.y-cnt;
    }
    base.x+=partial[7].x; base.y+=partial[7].y;
    __syncthreads();
  }
  if constexpr (!Fill) {if(!t) dest.row[i]=base; return;}
  // Issue the paths in CSR order. A single warp owns the row. Lanes
  // reaching the same column reserve adjacent slots in lane order, so
  // the FP64 assembly order is independent of atomic arrival times.
  if(t>=32) return;
  for(unsigned k=begin;k<end;++k) {
    const unsigned mid=s.col[k]%n,p=s.col[k]/n;
    if(!t) {
      const unsigned q=counts[mid]++;
      dest.integral[q]=pairs*pairs+p;
      dest.factor[q]=s.val[k]*.5;
    }
    __syncwarp();
    for(unsigned a=s.off[mid];a<s.off[mid+1];a+=32) {
      const bool active=a+t<s.off[mid+1];
      const unsigned col=active?s.col[a+t]:UINT_MAX;
      const unsigned j=active?col%n:UINT_MAX;
#if __CUDA_ARCH__ >= 700
      const unsigned peers=__match_any_sync(~0u,j);
      const int leader=__ffs(peers)-1;
      unsigned base=0;
      if(active && t==leader) {
        base=counts[j];
        counts[j]=base+__popc(peers);
      }
      const unsigned q=__shfl_sync(~0u,base,leader)+__popc(peers&((1u<<t)-1u));
#else
      unsigned q=0;
      for(int lane=0;lane<32;++lane) {
        if(active && t==lane) q=counts[j]++;
        __syncwarp();
      }
#endif
      if(active) {
        dest.integral[q]=p*pairs+col/n;
        dest.factor[q]=s.val[k]*.5*s.val[a+t];
      }
      __syncwarp();
    }
  }
}

// Read the diagonal out of the same Hamiltonian used for all products.
// Each row is sorted by the prefix scan, including empty rows.
__global__ void extract(int n,const uint2* row,const uint16_t* col,const double* mat,double* d) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n) return;
  unsigned l=row[i].x,r=row[i+1].x;
  while(l<r) {
    const unsigned m=l+(r-l)/2;
    if(col[m]<i) l=m+1;
    else r=m;
  }
  d[i]=(l<row[i+1].x && col[l]==i)?mat[l]:0.;
}

__global__ void assemble(Plan p,int nnz,const double* v,double* mat) {
  const int k=blockIdx.x*blockDim.x+threadIdx.x;
  if(k>=nnz) return;
  double sum=0.;
  const unsigned end=p.pos[k+1];
  for(unsigned j=p.pos[k];j<end;++j) sum+=p.factor[j]*v[p.integral[j]];
  mat[k]=sum;
}

template<int Width>
__global__ void spmm(int n,const uint2* __restrict__ row,const uint16_t* __restrict__ col,
                     const double* __restrict__ mat,const double* __restrict__ x,double* y) {
  constexpr int parts=Width<=2?32:64;
  const int i=(blockIdx.x*blockDim.x+threadIdx.x)/parts;
  const int lane=threadIdx.x%parts;
  const int tile=threadIdx.x/parts;
  __shared__ double cache[128/parts][Width][2];
  double value[Width]={};
  if(i<n) {
    const unsigned end=row[i+1].x;
    #pragma unroll 2
    for(unsigned k=row[i].x+lane;k<end;k+=parts) {
      const double a=mat[k];
      int j=col[k];
      #pragma unroll
      for(int s=0;s<Width;++s) value[s]+=a*x[j+s*n];
    }
  }
  #pragma unroll
  for(int shift=16;shift;shift/=2)
    #pragma unroll
    for(int s=0;s<Width;++s) value[s]+=__shfl_down_sync(~0u,value[s],shift);
  if constexpr(parts>32) {
    if(lane%32==0)
      for(int s=0;s<Width;++s) cache[tile][s][lane/32]=value[s];
    __syncthreads();
    if(lane<Width && i<n) y[i+lane*n]=cache[tile][lane][0]+cache[tile][lane][1];
  } else if(!lane && i<n) {
    for(int s=0;s<Width;++s) y[i+s*n]=value[s];
  }
}

// Keep the large diagonal shift out of the single precision accumulation.
// H and diag remain resident in FP64 for audits and retries.
__global__ void offdiag(int n,const uint2* row,const uint16_t* col,const double* h,float* out) {
  const int i=blockIdx.x;
  if (i<n)
    for (unsigned k=row[i].x+threadIdx.x;k<row[i+1].x;k+=blockDim.x)
      out[k]=col[k]==i ? 0.f : float(h[k]);
}

__global__ void pack_trial(int n,int cols,const double* x,float4* packed) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x,s=4*blockIdx.y;
  if (i<n) {
    x+=s*n+i;
    packed[blockIdx.y*n+i]=make_float4(float(x[0]),s+1<cols ? float(x[n]) : 0.f,
                                       s+2<cols ? float(x[2*n]) : 0.f,s+3<cols ? float(x[3*n]) : 0.f);
  }
}

// One warp per row. The final group may have fewer than four active roots.
template<int groups>
__global__ void trial_image(int n,int cols,const uint2* row,const uint16_t* col,const float* h,
                            const float4* packed,const double* diag,const double* x,double* y) {
  const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
  if (i>=n) return;
  float sum[4*groups]={};
#pragma unroll 4
  for (unsigned k=row[i].x+lane;k<row[i+1].x;k+=32) {
    const float a=h[k];
#pragma unroll
    for (int g=0;g<groups;++g) {
      const float4 v=packed[g*n+col[k]];
      sum[4*g]+=a*v.x; sum[4*g+1]+=a*v.y;
      sum[4*g+2]+=a*v.z; sum[4*g+3]+=a*v.w;
    }
  }
#pragma unroll
  for (int s=0;s<4*groups;++s) {
    float v=sum[s];
    for (int d=16;d;d/=2) v+=__shfl_down_sync(~0u,v,d);
    if (!lane && s<cols) y[s*n+i]=diag[i]*x[s*n+i]+double(v);
  }
}

struct Matrix {
  Buffer<unsigned char> trial;
  float4* packed=nullptr;
  double* diag=nullptr;
  float* off=nullptr;
  bool allow_trial=false,ready=false;
  FastSpmm fast;
  Buffer<uint2> row;
  Buffer<uint32_t> pos;
  Buffer<uint16_t> col,idx;
  Buffer<> coeff,values;
  int n=0,nnz=0;
  int capacity=0;
  Plan plan() {return {row.p,pos.p,col.p,idx.p,coeff.p};}
  void setup(int rows,int pairs,int states,const vector<uint32_t>& offsets,Csr s,size_t budget,const plan::CiPlan& config) {
    const auto mode=ci_tuning().matrix;
    const bool force=mode==CiTuning::Matrix::csr;
    if(mode==CiTuning::Matrix::implicit || states>8 || rows>65535 || pairs>255) return;
    int device;
    cudaDeviceProp hw{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&hw,device));
    const size_t bytes=rows*sizeof(unsigned);
    if(bytes+256>std::max(hw.sharedMemPerBlockOptin,hw.sharedMemPerBlock) || hw.warpSize!=32 || hw.major<7) return;
    size_t paths_total=0;
    for(int i=0;i<rows;++i) {
      const size_t w=offsets[i+1]-offsets[i];
      if(w>=46341) return;
      paths_total+=w*(w+1);
      if(paths_total>=INT_MAX) return;
    }
    if(!config.fits(rows,pairs,states,paths_total,0,budget)) return;
    if(bytes+256>hw.sharedMemPerBlock) {
      check(cudaFuncSetAttribute(paths<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
      check(cudaFuncSetAttribute(paths<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
    }
    row.resize(rows+1);
    paths<false><<<rows,256,bytes>>>(rows,pairs,s,plan());
    prefix<<<1,256>>>(rows,row.p);
    uint2 sizes{};
    check(cudaMemcpy(&sizes,row.p+rows,sizeof(sizes),cudaMemcpyDeviceToHost));
    if(sizes.y!=paths_total || !config.fits(rows,pairs,states,sizes.y,sizes.x,budget)
       || (!force && !config.prefer_matrix(rows,pairs,states,sizes.x))) {
      row.clear();
      return;
    }
    nnz=sizes.x;
    n=rows;
    const size_t spare=budget-config.matrix_bytes(rows,states,sizes.y,nnz);
    capacity=states;
    allow_trial=config.trial_cache(rows,states,nnz,spare);
    col.resize(nnz); values.resize(nnz);
    pos.resize(nnz+1); idx.resize(sizes.y); coeff.resize(sizes.y);
    check(cudaMemcpy(pos.p+nnz,&sizes.y,sizeof(unsigned),cudaMemcpyHostToDevice));
    paths<true><<<rows,256,bytes>>>(rows,pairs,s,plan());
    check(cudaGetLastError());
    std::cout<<"  CUDA_CSF_MATRIX nnz="<<nnz<<" contributions="<<sizes.y
             <<" ao="<<config.ao<<" aux="<<config.aux<<" budget="<<budget<<std::endl;
  }
  void diagonal(double* dst) const {
    extract<<<(n+127)/128,128>>>(n,row.p,col.p,values.p,dst);
    check(cudaGetLastError());
  }
  // Shared across Davidson and Schur until the active integrals change.
  bool prepare_trial() {
    if (!allow_trial || ready) return ready;
    if (!trial.p) {
      const size_t bytes=plan::CiPlan::trial_bytes(n,capacity,nnz);
      auto status=cudaMalloc(&trial.p,bytes);
      if (status==cudaErrorMemoryAllocation) {
        cudaGetLastError();
        trial.p=nullptr;
        allow_trial=false;
        return false;
      }
      check(status);
      trial.count=bytes;
      auto& traffic=device_traffic();
      traffic.live+=bytes;
      traffic.peak=std::max(traffic.peak,traffic.live);
      packed=reinterpret_cast<float4*>(trial.p);
      diag=reinterpret_cast<double*>(packed+size_t(n)*((capacity+3)/4));
      off=reinterpret_cast<float*>(diag+n);
    }
    diagonal(diag);
    offdiag<<<n,256>>>(n,row.p,col.p,values.p,off);
    check(cudaGetLastError());
    ready=true;
    return true;
  }
  void trial_apply(int cols,const double* x,double* y) {
    if (!ready || cols<1 || cols>capacity) throw runtime_error("Invalid trial image dimensions");
    const int groups=(cols+3)/4;
    pack_trial<<<dim3((n+255)/256,groups),256>>>(n,cols,x,packed);
    if (groups==1)
      trial_image<1><<<(n+3)/4,128>>>(n,cols,row.p,col.p,off,packed,diag,x,y);
    else
      trial_image<2><<<(n+3)/4,128>>>(n,cols,row.p,col.p,off,packed,diag,x,y);
    check(cudaGetLastError());
  }
  void build(const double* v) {
    ready=false;
    if(nnz) assemble<<<(nnz+255)/256,256>>>(plan(),nnz,v,values.p);
  }
  template<int Width>
  void launch(const double* x,double* y) {
    constexpr int rows_per_block=Width<=2?4:2;
    spmm<Width><<<(n+rows_per_block-1)/rows_per_block,128>>>(n,row.p,col.p,values.p,x,y);
  }
  void apply(int width,const double* x,double* y) {
    if (fast.apply(n,width,row.p,col.p,values.p,x,y)) return;
    switch(width) {
      case 1:launch<1>(x,y);break;
      case 2:launch<2>(x,y);break;
      case 3:launch<3>(x,y);break;
      case 4:launch<4>(x,y);break;
      case 5:launch<5>(x,y);break;
      case 6:launch<6>(x,y);break;
      case 7:launch<7>(x,y);break;
      case 8:launch<8>(x,y);break;
    }
    check(cudaGetLastError());
  }
};
}
