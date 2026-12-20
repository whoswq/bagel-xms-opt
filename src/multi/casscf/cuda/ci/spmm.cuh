// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside bagel::gpu::ci_matrix.
#pragma once

// Pack pairs of trial columns for aligned 16-byte gathers. A padded
// lane on odd batches never reads or writes a nonexistent vector.
template<int Width>
__global__ void pack_spmm(int n,const double* __restrict__ x,double2* __restrict__ packed) {
  constexpr int pairs=(Width+1)/2;
  __shared__ double2 tile[pairs][33];
  const int t=threadIdx.x,row=32*blockIdx.x+t%32,s=2*(t/32);
  if (row<n) {
    const double v=x[row+s*n];
    const double u=s+1<Width ? x[row+(s+1)*n] : 0.;
    tile[t/32][t%32]=make_double2(v,u);
  }
  __syncthreads();
  const int j=32*blockIdx.x+t/pairs;
  if (j<n) packed[j*pairs+t%pairs]=tile[t%pairs][t/pairs];
}

// One group of Lanes adjacent threads shares a single CSR entry and
// gathers all trial columns for it. Each warp reads full sectors from
// the much smaller, reused X, including for irregular column indices.
template<int Width,int Lanes,int Parts>
__global__ void spmm_grouped(int n,const uint2* __restrict__ row,
                             const uint16_t* __restrict__ col,const double* __restrict__ mat,
                             const double2* __restrict__ x,double* __restrict__ y) {
  constexpr int pairs=(Width+1)/2,loads=pairs/Lanes;
  static_assert(pairs%Lanes==0 && (Parts==32 || Parts==64));
  const int i=(blockIdx.x*blockDim.x+threadIdx.x)/Parts;
  const int lane=threadIdx.x%Parts,root=lane%Lanes;
  double2 sum[loads]={};
  if (i<n) {
    const unsigned end=row[i+1].x;
    #pragma unroll 4
    for (unsigned k=row[i].x+lane/Lanes;k<end;k+=Parts/Lanes) {
      const double a=mat[k];
      const int base=pairs*col[k]+root;
      #pragma unroll
      for (int j=0;j<loads;++j) {
        const double2 v=x[base+j*Lanes];
        sum[j].x+=a*v.x;
        sum[j].y+=a*v.y;
      }
    }
  }
  #pragma unroll
  for (int shift=16;shift>=Lanes;shift/=2) {
    #pragma unroll
    for (int j=0;j<loads;++j) {
      sum[j].x+=__shfl_down_sync(~0u,sum[j].x,shift);
      sum[j].y+=__shfl_down_sync(~0u,sum[j].y,shift);
    }
  }
  if constexpr (Parts==64) {
    __shared__ double2 partial[128/Parts][pairs];
    const int tile=threadIdx.x/Parts;
    if (lane>=32 && lane<32+Lanes)
      for (int j=0;j<loads;++j) partial[tile][root+j*Lanes]=sum[j];
    __syncthreads();
    if (lane<Lanes) {
      for (int j=0;j<loads;++j) {
        const double2 rhs=partial[tile][root+j*Lanes];
        sum[j].x+=rhs.x;
        sum[j].y+=rhs.y;
      }
    }
  }
  if (lane<Lanes && i<n) {
    #pragma unroll
    for (int j=0;j<loads;++j) {
      const int s=2*(root+j*Lanes);
      y[i+s*n]=sum[j].x;
      if (s+1<Width) y[i+(s+1)*n]=sum[j].y;
    }
  }
}

struct FastSpmm {
  Buffer<> packed;
  int mode=ci_tuning().spmm;

  template<int Width>
  void run(int n,const uint2* row,const uint16_t* col,const double* mat,const double* x,double* y) {
    constexpr int pairs=(Width+1)/2;
    packed.resize(size_t(2)*pairs*n);
    auto* ptr=reinterpret_cast<double2*>(packed.p);
    pack_spmm<Width><<<(n+31)/32,32*pairs>>>(n,x,ptr);
    check(cudaGetLastError());
    if constexpr (pairs==4) {
      if (mode==4) {
        spmm_grouped<Width,4,64><<<(n+1)/2,128>>>(n,row,col,mat,ptr,y);
        return;
      }
    }
    spmm_grouped<Width,2,64><<<(n+1)/2,128>>>(n,row,col,mat,ptr,y);
  }

  bool apply(int n,int width,const uint2* row,const uint16_t* col,
             const double* mat,const double* x,double* y) {
    if (!mode || n<1024) return false;
    switch (width) {
      case 4: run<4>(n,row,col,mat,x,y); break;
      case 7: run<7>(n,row,col,mat,x,y); break;
      case 8: run<8>(n,row,col,mat,x,y); break;
      default: return false;
    }
    check(cudaGetLastError());
    return true;
  }
};
