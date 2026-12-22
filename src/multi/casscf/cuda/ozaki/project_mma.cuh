// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "mma.cuh"
#include "source.cuh"
#ifdef BAGEL_CAS_LOAD_MMA
namespace bagel::gpu::oz2::project::packed {
// Twelve m16n8k32 fragments per group, zero-padding the tail of B.
constexpr int columns=12*8, threads=128;

// The projection launches all moduli together. Assemble both halves
// using the same reciprocal constants as the direct half transform.
struct Divisors {
  uint4 table[18]{};
  explicit Divisors(int count) {
    const int half=count/2;
    for (int first : {0,half}) {
      imul::Divisors part(first,half);
      for (int j=0;j<half;++j) table[first+j]=part.table[j];
    }
  }
};

// Map contiguous FP64 L_O rows to the IMMA A operand in one pass.
// The xor maps each half-warp of register fragments to distinct double banks.
template<unsigned Count>
__global__ void encode_lo(const double* __restrict__ lo,int rows,int n,
                          const int16_t* __restrict__ shifts,
                          char4* __restrict__ code,size_t plane4) {
  static_assert(Count==14 || Count==18);
  static_assert(gm::common::table::log2P<i8,Count,false> < 70.f);
  __shared__ double tile[32][32];
  const int t=threadIdx.x, first=blockIdx.x*32, base=blockIdx.y*32;
  const int x=t%32;
#pragma unroll
  for (int y=t/32;y<32;y+=8)
    tile[y][x^(y/4)]=(first+x<rows && base+y<n) ? lo[size_t(base+y)*rows+first+x] : 0.;
  __syncthreads();
  const int i=(t/128)*16+(t/16)%8+(t%2)*8;
  const int j=(t/4)%4+(t/2%2)*4;
  const int s=first+i<rows ? -int(shifts[first+i]) : 0;
  dn18::Digits values[4];
#pragma unroll
  for (int r=0;r<4;++r) values[r]=dn18::split(tile[4*j+r][i^j],s);
  auto out=code+(size_t(blockIdx.x)*gridDim.y+blockIdx.y)*256+t;
  dn18::store<0,Count>(out,plane4,values[0],values[1],values[2],values[3]);
}
template<int Ahead,bool Short>
__global__ void packed_product(const uint4* __restrict__ a,const uint2* __restrict__ b,
                               unsigned* __restrict__ prod,int ld,int cols,int pitch,Divisors div) {
#if __CUDA_ARCH__ >= 800
  unsigned lane=threadIdx.x%32,z=blockIdx.y,mu=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if (mu>=ld/32) return;
  unsigned steps=pitch/32;
  auto ap=a+(size_t(z*(ld/32)+mu)*steps)*64+lane;
  auto bp=b+z*steps*384+lane;
  int acc[12][2][4]={};
  for (unsigned k=0;k<steps;++k) {
    uint4 x=ap[64*k],y=ap[64*k+32];
    uint2 early[Ahead ? Ahead : 1];
#pragma unroll
    for (int j=0;j<Ahead;++j) early[j]=__ldg(bp+384*k+j*32);
    unsigned first[4]={x.x,x.y,x.z,x.w},second[4]={y.x,y.y,y.z,y.w};
#pragma unroll
    for (int j=0;j<12;++j) {
      auto rhs=j<Ahead ? early[j] : bp[384*k+j*32];
      load_mma::mma(acc[j][0],first,rhs.x,rhs.y);
      load_mma::mma(acc[j][1],second,rhs.x,rhs.y);
    }
  }
  auto d=div.table[z];
  imul::store<Short>(acc,d,prod,ld,cols,z,mu*32,lane);
#endif
}

// Keep the projection inner loop and writeback specialized together.
// The general reciprocal remains available beyond the short-dot bound.
inline auto kernel(int pitch) {
  return pitch<=imul::short_pitch ? packed_product<6,true> : packed_product<3,false>;
}

inline bool available(int pitch) {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr,kernel(pitch))!=cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return attr.binaryVersion>=80 && attr.ptxVersion>=80 && attr.maxThreadsPerBlock>=threads;
}

// A retains its original footprint, including the scale vector at the end.
// Only the residue plane layout changes, so a fallback must regenerate A.
template<unsigned Count,class Layout>
inline void encode(const Layout& l,int rows,int n,int pitch,const double* lo,int8_t* a,int16_t* sa) {
  gm::scaling::fast::calc_sft_rowwise_launch<double,i8,Count,CUBLAS_FILL_MODE_FULL,CUBLAS_DIAG_NON_UNIT>(
      nullptr,rows,n,lo,rows,sa,reinterpret_cast<double*>(a));
  encode_lo<Count><<<dim3(l.ld/32,pitch/32),256>>>(lo,rows,n,sa,reinterpret_cast<char4*>(a),l.a/4);
}

template<unsigned Count,class Layout>
inline int8_t* multiply(const Layout& l,int o,int pitch,const int8_t* a,int8_t* b) {
  auto rhs=reinterpret_cast<uint2*>(b+l.c_offset);
  auto products=b+l.c_offset+size_t(Count)*pitch*columns;
  load_mma::pack<<<dim3(pitch/32,Count),columns*4>>>(reinterpret_cast<unsigned*>(b),rhs,pitch,o);
  auto product=kernel(pitch);
  product<<<dim3((l.ld+threads-1)/threads,Count),threads>>>(
      reinterpret_cast<const uint4*>(a),rhs,reinterpret_cast<unsigned*>(products),l.ld,o,pitch,
      Divisors(Count));
  return products;
}
} // namespace bagel::gpu::oz2::project::packed
#endif
