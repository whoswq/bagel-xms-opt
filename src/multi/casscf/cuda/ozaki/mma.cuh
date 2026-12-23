// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Shared requirements of the fused projection and the direct half transform.
// Include after packed_encode.cuh, outside namespace bagel::gpu.
#ifdef BAGEL_GEMMUL8_PACKED
#if __has_include(<../src/oz2/mod/crt_group.hpp>) && \
    __has_include(<../src/oz2/undo_scaling/rescale.hpp>) && \
    __has_include(<../src/oz2/scaling/fast/scaling_fast_declaration.hpp>)
#define BAGEL_CAS_FUSED_EPILOGUE 1
#include <../src/oz2/mod/crt_group.hpp>
#include <../src/oz2/undo_scaling/rescale.hpp>
#include <../src/oz2/scaling/fast/scaling_fast_declaration.hpp>
#include <stdexcept>
#endif
#endif

#if defined(BAGEL_CAS_FUSED_EPILOGUE) && __has_include(<../src/oz2/undo_scaling/final_reduction.hpp>)
#define BAGEL_CAS_LOAD_MMA 1
#include <src/gpu/int8_mma.cuh>
namespace bagel::gpu::oz2 {
namespace imul {
template<int Tile,int Count>
__global__ void restore(const int8_t* __restrict__ residue,const int16_t* __restrict__ sa,
                        const int16_t* __restrict__ sb,double* __restrict__ out,
                        int n,int q,int b,unsigned ld) {
  __shared__ double tile[Tile][33];
  const unsigned x=threadIdx.x,y=threadIdx.y,i=blockIdx.z;
  const unsigned mu=blockIdx.x*32+x,base=blockIdx.y*Tile;
#pragma unroll 1
  for (unsigned j=y;j<Tile;j+=8) {
    unsigned p=base+j;
    if (mu<n && p<b) {
      unsigned row=p*n+mu;
      unsigned idx=(row&~31u)+4*(row&7u)+((row>>3)&3u)+i*ld;
      auto v=gm::undo_scaling::reconstruct_from_crt<double,i8,Count>(
          residue+idx,ld*gridDim.z,gm::undo_scaling::crt_tail<i8>{},idx);
      tile[j][x]=gm::undo_scaling::rescale_crt<double>(v,int(sa[row])+int(sb[i]));
    }
  }
  __syncthreads();
#pragma unroll
  for (unsigned j=y;j<Tile;j+=8) {
    unsigned t=x+32*j,u=blockIdx.x*32+t/Tile,r=base+t%Tile;
    if (u<n && r<b) out[r+size_t(q)*(i+gridDim.z*u)]=tile[t%Tile][t/Tile];
  }
}
} // namespace imul
} // namespace bagel::gpu::oz2
#endif
