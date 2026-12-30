// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/cuda/runtime.cuh>
#include <cstdint>
#include <mma.h>

namespace bagel { namespace cc { namespace cc3 { namespace tensor {
namespace detail {

// Both TN operands contain contiguous vectors of length k. Store a
// 16-by-16 tile as eight signed base-128 digit planes, 2048 bytes total.
using Digit=signed char;
constexpr int warps=4,invalid=1024;
struct Panel {
  double** src;
  Digit* data;
  int *index,*exponent;
  int rows,tiles;
};

inline int tiles(int n) { return (n+15)/16; }
inline bool valid(int v) { return v>=2 && v<=126; } // v^2 < 16000

// Find the first occurrence of each matrix in this batch. The particle
// panel is shared by all triples with a common occupied label.
__global__ void locate(Panel a,Panel b,int count) {
  const Panel p=blockIdx.y ? b : a;
  const int lane=threadIdx.x%32,s=blockIdx.x*warps+threadIdx.x/32;
  if (s>=count) return;
  int first=s;
  for (int i=lane;i<s;i+=32)
    if (p.src[i]==p.src[s]) { first=i; break; }
  for (int d=16;d;d/=2) first=min(first,__shfl_down_sync(0xffffffffu,first,d));
  if (!lane) p.index[s]=first;
}

// Choose 2^e strictly above the largest absolute value in each vector.
// Comparing exponent bits also detects NaNs and infinities. Restrict e
// to leave headroom for the scale product, dot product and restoration.
// An invalid vector propagates NaN for the caller's full FP64 retry.
__global__ void scales(Panel a,Panel b,int k) {
  const int lane=threadIdx.x%32,q=blockIdx.x*warps+threadIdx.x/32,s=blockIdx.y;
  const Panel p=q<a.rows ? a : b;
  const int row=q<a.rows ? q : q-a.rows;
  if (row>=p.rows || p.index[s]!=s) return;
  const double* x=p.src[s]+row*k;
  int peak=0;
  #pragma unroll 4
  for (int h=lane;h<k;h+=32) {
    const double t=x[h];
    const int bits=(__double2hiint(t)>>20)&2047;
    peak=max(peak,t==0. ? 0 : max(1,bits));
  }
  for (int d=16;d;d/=2) peak=max(peak,__shfl_down_sync(0xffffffffu,peak,d));
  if (!lane) {
    const int e=peak ? peak-1022 : 0;
    p.exponent[s*p.rows+row]=e>=-480 && e<=480 ? e : invalid;
  }
}

__global__ void encode(Panel a,Panel b,int k,int kt) {
  const int z=blockIdx.x%kt,t=blockIdx.x/kt,s=blockIdx.y;
  const Panel p=t<a.tiles ? a : b;
  if (p.index[s]!=s) return;
  const int tile=t<a.tiles ? t : t-a.tiles;
  const int row=16*tile+threadIdx.x/16,h=16*z+threadIdx.x%16;
  double x=0.;
  if (row<p.rows && h<k) {
    const int e=p.exponent[s*p.rows+row];
    // Truncate once at bit 56, then extract all eight signed digits.
    if (e!=invalid) x=p.src[s][row*k+h]*__hiloint2double((1023+56-e)<<20,0);
  }
  const unsigned long long bits=__double2ll_rz(fabs(x));
  Digit* dst=p.data+((size_t(s)*p.tiles+tile)*kt+z)*2048+threadIdx.x;
  #pragma unroll
  for (int d=0;d<8;++d) {
    const int digit=(bits>>(49-7*d))&127;
    dst[256*d]=Digit(x<0. ? -digit : digit);
  }
}

__device__ inline double restore(int e) {
  return __hiloint2double(e==invalid ? 0x7ff80000 : (1023+e)<<20,0);
}

// The longest diagonal contains eight complete dot products. Its exact
// magnitude is bounded by 8*128^2*16000 < INT_MAX. Lower diagonals have
// weights below 2^-56 per digit product and are discarded in this route.
__global__ void multiply(Panel pa,Panel pb,int kt,double** c,bool add) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using namespace nvcuda;
  const int warp=threadIdx.x/32,lane=threadIdx.x%32;
  const int tile=blockIdx.x*warps+warp,s=blockIdx.y;
  if (tile>=pa.tiles*pb.tiles) return;
  const int it=tile%pa.tiles,jt=tile/pa.tiles;
  const int ia=pa.index[s],ib=pb.index[s];
  const Digit* a=pa.data+(size_t(ia)*pa.tiles+it)*kt*2048;
  const Digit* b=pb.data+(size_t(ib)*pb.tiles+jt)*kt*2048;
  using A=wmma::fragment<wmma::matrix_a,16,16,16,Digit,wmma::row_major>;
  using B=wmma::fragment<wmma::matrix_b,16,16,16,Digit,wmma::col_major>;
  using C=wmma::fragment<wmma::accumulator,16,16,16,int>;
  C acc[8];
  #pragma unroll
  for (int d=0;d<8;++d) wmma::fill_fragment(acc[d],0);
  #pragma unroll 1
  for (int z=0;z<kt;++z) {
    B bf[8];
    #pragma unroll
    for (int j=0;j<8;++j) wmma::load_matrix_sync(bf[j],b+(z*8+j)*256,16);
    #pragma unroll
    for (int i=0;i<8;++i) {
      A af;
      wmma::load_matrix_sync(af,a+(z*8+i)*256,16);
      #pragma unroll
      for (int j=0;j<8-i;++j) wmma::mma_sync(acc[i+j],af,bf[j],acc[i+j]);
    }
  }
  // The mapping of fragment elements to lanes is architecture dependent.
  // Stage one diagonal per warp. Each group of four coefficients is
  // bounded by 2^31*(128^3 + 128^2 + 128 + 1) < 2^53.
  __shared__ __align__(32) int stage[warps][256];
  long long word[8]={};
  double high[8];
  #pragma unroll
  for (int d=0;d<8;++d) {
    wmma::store_matrix_sync(stage[warp],acc[d],16,wmma::mem_col_major);
    __syncwarp();
    #pragma unroll
    for (int q=0;q<8;++q) {
      word[q]=(d==4 ? 0LL : word[q]*128)+stage[warp][lane+q*32];
      if (d==3) high[q]=double(word[q]);
    }
    __syncwarp();
  }
  const int i=16*it+lane%16;
  if (i>=pa.rows) return;
  double* dst=c[s];
  const double scale=restore(pa.exponent[ia*pa.rows+i])*0x1p-35;
  #pragma unroll
  for (int q=0;q<8;++q) {
    const int j=16*jt+lane/16+q*2;
    if (j<pb.rows) {
      const int id=j*pa.rows+i;
      const double factor=scale*restore(pb.exponent[ib*pb.rows+j]);
      const double val=high[q]+double(word[q])*0x1p-28;
      dst[id]=val*factor+(add ? dst[id] : 0.);
    }
  }
#else
  // available() excludes builds without the integer Tensor Core path.
  if (!blockIdx.x && !threadIdx.x) c[blockIdx.y][0]=restore(invalid);
#endif
}

inline size_t capacity(int m,int n,int k,int count) {
  const size_t rows=size_t(tiles(m)+tiles(n))*16*count;
  // Up to three words for 32-byte WMMA alignment, one word per eight
  // digit planes, two exponents per word and two index arrays.
  return 3+rows*tiles(k)*16+rows/2+count;
}
} // namespace detail

inline size_t words(int v,int count) {
  if (!detail::valid(v) || count<=0 || count>65535) return 0;
  return std::max(detail::capacity(v,v*v,v,count),detail::capacity(v,v,v*v,count));
}

inline bool available(int v) {
  if (!detail::valid(v)) return false;
  int device;
  gpu::check(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  gpu::check(cudaGetDeviceProperties(&prop,device));
  if (10*prop.major+prop.minor<75) return false;
  cudaFuncAttributes attr{};
  gpu::check(cudaFuncGetAttributes(&attr,detail::multiply));
  return attr.ptxVersion>=75 && attr.binaryVersion>=75;
}

// The first and fourth occupied-triple products share the same scratch.
// Input matrices have leading dimension k, output leading dimension m.
inline void product(int m,int n,int k,double** a,double** b,double** c,int count,
                    bool add,double* work) {
  using namespace detail;
  if (!words(m,count) || !((n==m*m && k==m) || (n==m && k==m*m)))
    throw std::invalid_argument("CC3 tensor product dimensions");
  const int mt=tiles(m),nt=tiles(n),kt=tiles(k);
  const size_t plane=size_t(kt)*2048*count;
  auto data=reinterpret_cast<Digit*>((reinterpret_cast<std::uintptr_t>(work)+31)&~std::uintptr_t(31));
  auto index=reinterpret_cast<int*>(data+(mt+nt)*plane);
  Panel pa{a,data,index,index+2*count,m,mt};
  Panel pb{b,data+mt*plane,index+count,pa.exponent+m*count,n,nt};
  locate<<<dim3((count+warps-1)/warps,2),32*warps>>>(pa,pb,count);
  gpu::check(cudaGetLastError());
  scales<<<dim3((m+n+warps-1)/warps,count),32*warps>>>(pa,pb,k);
  gpu::check(cudaGetLastError());
  encode<<<dim3((mt+nt)*kt,count),256>>>(pa,pb,k,kt);
  gpu::check(cudaGetLastError());
  multiply<<<dim3((mt*nt+warps-1)/warps,count),32*warps>>>(pa,pb,kt,c,add);
  gpu::check(cudaGetLastError());
}

} } } } // namespace bagel::cc::cc3::tensor
