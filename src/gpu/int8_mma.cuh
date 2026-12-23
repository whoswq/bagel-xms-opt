// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Shared by the CASSCF half transform and projection with GEMMul8 3.5.7.
#include <../src/oz2/undo_scaling/final_reduction.hpp>
#include <../src/oz2/undo_scaling/rescale.hpp>
namespace bagel::gpu::oz2 {
namespace imul {
constexpr int short_pitch=1024;
template<int Count> struct Divisors {
  uint4 table[Count]{};
  explicit Divisors(int offset=0) {
    for (int i=0;i<Count;++i) {
      unsigned p=gm::common::table::moduli_int8[i+offset];
      table[i]=make_uint4(p,unsigned((1ull<<32)/p),(0x80000000u/p)*p+p/2,p/2);
    }
  }
};
#if __CUDA_ARCH__ >= 800
// |dot| <= 2^30. Shift by a multiple of p plus floor(p/2), then one
// correction of the truncated reciprocal suffices for the unsigned input.
__device__ __forceinline__ unsigned centered(int v,uint4 d) {
  unsigned a=unsigned(v)+d.z;
  unsigned r=a-__umulhi(a,d.y)*d.x;
  return (r>=d.x ? r-d.x : r)-d.w;
}

// Up to 1024 signed INT8 products give |v| <= 2^24. Rounding 2^32/p
// introduces at most 1/512 error in v/p, less than 1/(2p) for odd
// p <= 255. The fractional part after adding 1/2 therefore stays
// on the correct side of the wrap. Multiplication by p and flooring
// recovers the shifted residue (half-unit margin). For p=256 the
// reciprocal is exact, including the tie that represents -128.
__device__ __forceinline__ uint4 rounded(uint4 d) {
  d.y+=(0u-d.x*d.y)>d.w;
  return d;
}
__device__ __forceinline__ unsigned centered_short(int v,uint4 d) {
  return __umulhi(unsigned(v)*d.y+0x80000000u,d.x)-d.w;
}

// Both half and projection products use the same interleaved CRT
// layout. Each word holds rows r, r+8, r+16, r+24 of one column.
template<bool Short,int Groups>
__device__ __forceinline__ void store(const int (&acc)[Groups][2][4],uint4 d,
    unsigned* prod,int ld,int cols,unsigned mod,unsigned first,unsigned lane) {
  if constexpr (Short) d=rounded(d);
  auto reduce=[&](int v) { return Short ? centered_short(v,d) : centered(v,d); };
#pragma unroll
  for (int j=0;j<Groups;++j) {
#pragma unroll
    for (int e=0;e<2;++e) {
      unsigned x0=reduce(acc[j][0][e]),x1=reduce(acc[j][0][e+2]);
      unsigned x2=reduce(acc[j][1][e]),x3=reduce(acc[j][1][e+2]);
      unsigned word=__byte_perm(__byte_perm(x0,x1,0x4040),__byte_perm(x2,x3,0x4040),0x5410);
      const int col=j*8+2*(lane%4)+e;
      if (col<cols) prod[(mod*cols+col)*(ld/4)+first/4+lane/4]=word;
    }
  }
}
#endif

} // namespace imul

namespace load_mma {
__device__ __forceinline__ void mma(int* c,const unsigned* a,unsigned b0,unsigned b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3])
               : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
#endif
}

// Pack RHS fragments once per trial so the IMMA B operands of a warp
// come from a contiguous span, including the zero-padded tail columns.
static __global__ void pack(const unsigned* raw,uint2* dst,int pitch,int cols) {
  unsigned lane=threadIdx.x%32,j=threadIdx.x/32, col=j*8+lane/4;
  unsigned k=blockIdx.x*8, mod=blockIdx.y;
  size_t at=size_t(mod*cols+col)*(pitch/4)+k+lane%4;
  dst[(mod*gridDim.x+blockIdx.x)*blockDim.x+threadIdx.x]=
      col<cols ? make_uint2(raw[at],raw[at+4]) : make_uint2(0,0);
}

// Group two adjacent column fragments for one 16-byte asynchronous copy.
// Both layouts use the same workspace and keep zero-padded columns.
static __global__ void pack_pairs(const unsigned* raw,uint4* dst,int pitch,int cols) {
  unsigned lane=threadIdx.x%32, col=(threadIdx.x/32)*16+lane/4;
  auto fragment=[&](unsigned c) {
    size_t at=size_t(blockIdx.y*cols+c)*(pitch/4)+blockIdx.x*8+lane%4;
    return c<cols ? make_uint2(raw[at],raw[at+4]) : make_uint2(0,0);
  };
  auto x=fragment(col), y=fragment(col+8);
  dst[(blockIdx.y*gridDim.x+blockIdx.x)*blockDim.x+threadIdx.x]=make_uint4(x.x,x.y,y.x,y.y);
}

// Gathering 32 rows of 32 doubles needs eight warps, even if only
// seven moduli are multiplied in this pass of the 14-modulus transform.
__host__ __device__ constexpr int block_threads(int mods) { return (mods<8 ? 8 : mods)*32; }

// One block gathers 32 rows from the AO triangle. Each compute warp
// handles one modulus in the current group and all occupied columns.
// Keep the warp-indexed divisor table in parameter space. Otherwise
// nvcc can copy the seven-entry table onto every thread's local stack.
template<int N,int Mods,class Encoder>
__global__ void __launch_bounds__(block_threads(Mods),1) multiply(const double* __restrict__ tri,
                          const int16_t* __restrict__ shifts,const uint4* __restrict__ b,
                          unsigned* __restrict__ dst,int n,int rows,int cols,int pitch,
                          int stride,int ld,const __grid_constant__ imul::Divisors<Mods> div) {
#if __CUDA_ARCH__ >= 800
  constexpr unsigned M=32;
  static_assert((Mods==7 || Mods==9) && N%16==0);
  // Double buffering makes one barrier per K chunk sufficient. XOR bit
  // two with bit five to spread fragment loads across shared banks.
  __shared__ unsigned plane[2][Mods][M*8];
  extern __shared__ uint4 bstage[];
  const unsigned t=threadIdx.x, warp=t/32, lane=t%32;
  const unsigned first=blockIdx.x*M, row=first+t/8;
  const bool active=t<M*8 && row<rows;
  const int shift=active ? -int(shifts[row]) : 0;
  const unsigned iq=active ? row/unsigned(n) : 0, mu=row-iq*unsigned(n);
  const double* src=tri+size_t(iq)*stride;
  const unsigned lower=mu*(mu+1)/2;
  const unsigned first_y=4*(t%8);
  __shared__ __align__(16) double stage[4][M*8];
  auto fetch=[&](unsigned base) {
#pragma unroll
    for (unsigned j=0;j<4;++j) {
      const unsigned y=base+j;
      const bool take=active && y<n;
      const unsigned index=y<mu ? lower+y : y*(y+1)/2+mu;
      const unsigned addr=unsigned(__cvta_generic_to_shared(&stage[j][t]));
      asm volatile("cp.async.ca.shared.global [%0],[%1],8,%2;" ::
                   "r"(addr), "l"(src + (take ? index : 0)), "r"(take ? 8 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if (t<M*8) fetch(first_y);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  int acc[N/8][M/16][4]={};
  for (unsigned k=0;k<pitch;k+=32) {
    const unsigned slot=(k/32)&1;
    if (Mods==9 || warp<Mods) {
      const uint4* pairs=b+(warp*(pitch/32)+k/32)*(N*2)+lane;
#pragma unroll
      for (int j=0;j<N/16;++j) {
        unsigned addr=unsigned(__cvta_generic_to_shared(bstage+j*Mods*32+t));
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"(addr),"l"(pairs+j*32) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    if (t<M*8) {
      typename Encoder::Value v[4];
#pragma unroll
      for (unsigned j=0;j<4;++j) v[j]=Encoder::scale(stage[j][t],shift);
      if (k+32<pitch) fetch(first_y+k+32);
      Encoder::store(reinterpret_cast<char4*>(&plane[slot][0][0])+(t ^ ((t&32)>>3)),v);
    }
    __syncthreads();
    unsigned a[M/16][4];
    // Each thread owns its B slots and any next-tile A loads.
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    // The gather-only warp must reach every barrier and drain its
    // A loads, but owns no B fragment, accumulator or modulus plane.
    if constexpr (Mods==7) if (warp>=Mods) continue;
#pragma unroll
    for (int i=0;i<M/16;++i) {
      // Four groups of eight lanes select rows 0..15 twice, first
      // for the low K half, then the high half. Undo the bank XOR.
      unsigned at=(i*16+(lane&15))*8+((lane&4)^((lane>>2)&4));
      unsigned addr=unsigned(__cvta_generic_to_shared(&plane[slot][warp][at]));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
          : "=r"(a[i][0]),"=r"(a[i][1]),"=r"(a[i][2]),"=r"(a[i][3]) : "r"(addr) : "memory");
    }
#pragma unroll
    for (int j=0;j<N/16;++j) {
      auto z=bstage[j*Mods*32+t];
#pragma unroll
      for (int i=0;i<M/16;++i) mma(acc[j*2][i],a[i],z.x,z.y);
#pragma unroll
      for (int i=0;i<M/16;++i) mma(acc[j*2+1][i],a[i],z.z,z.w);
    }
  }
  if constexpr (Mods==7) if (warp>=Mods) return;
  auto d=div.table[warp];
  if (pitch<=imul::short_pitch) imul::store<true>(acc,d,dst,ld,cols,warp,first,lane);
  else imul::store<false>(acc,d,dst,ld,cols,warp,first,lane);
#endif
}

} // namespace load_mma
} // namespace bagel::gpu::oz2
