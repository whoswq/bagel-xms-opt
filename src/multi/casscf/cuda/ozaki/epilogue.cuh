// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Optional CASSCF half transform for GEMMul8's packed real INT8 layout.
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

namespace bagel::gpu::oz2 {
namespace epilogue {
constexpr unsigned mods=13;
using Plan=gm::common::crt_group_plan<i8,mods,false>;
using Tree=gm::undo_scaling::crt::node<Plan,0,Plan::count>;

// Keep the original moduli, grouping, integer CRT tree and FP64 rescaling.
// Instead of reading each group from a plane of reduced residues, compute
// that group in registers when its leaf is requested by the tree.
struct Products {
  static constexpr bool complex=false;
  const int32_t* ptr;
  unsigned index, stride;
  template<unsigned I> __device__ __forceinline__ uint2 load() const {
    constexpr unsigned first=Plan::groups.first[I], end=Plan::groups.first[I+1];
    const gm::mod::crt_group_input<i8,mods,false,first,end>
        in{ptr+size_t(first)*stride,index,stride};
    return {gm::mod::crt_group_value<i8,mods,false,first,end>(in),0};
  }
};

// Input (mu + n*p, orbital, modulus) -> output (p, orbital, mu).
// Each warp reads contiguous AO indices. The shared memory tile permutes
// these into contiguous auxiliary strips without a global FP64 temporary.
template<int Tile>
__global__ void restore(const int32_t* __restrict__ products,
                        const int16_t* __restrict__ sa,const int16_t* __restrict__ sb,
                        double* __restrict__ out,int n,int q,int b,unsigned ld) {
  static_assert(Tile==8 || Tile==16 || Tile==32,"invalid CRT transpose tile");
  __shared__ double tile[Tile][33];
  const unsigned x=threadIdx.x, y=threadIdx.y, i=blockIdx.z;
  const unsigned mu=blockIdx.x*32+x, base=blockIdx.y*Tile;
#pragma unroll
  for (unsigned j=y;j<Tile;j+=8) {
    const unsigned p=base+j;
    if (mu<n && p<b) {
      const unsigned row=p*n+mu;
      const Products raw{products,row+i*ld,ld*gridDim.z};
      const auto value=Tree::reconstruct(raw);
      constexpr auto modulus=Tree::modulus;
      const double v=gm::undo_scaling::crt::centered_double(value.re,modulus);
      tile[j][x]=gm::undo_scaling::rescale_crt<double>(v,int(sa[row])+int(sb[i]));
    }
  }
  __syncthreads();
#pragma unroll
  for (unsigned j=y;j<Tile;j+=8) {
    const unsigned t=x+32*j, u=blockIdx.x*32+t/Tile, r=base+t%Tile;
    if (u<n && r<b) out[r+size_t(q)*(i+gridDim.z*u)]=tile[t%Tile][t/Tile];
  }
}

struct Layout {
  size_t ld, a, b, c, c_offset;
  Layout(int n,int rows,int cols,int pitch):
      ld(gm::common::padding(size_t(n)*rows)),a(ld*pitch),b(size_t(pitch)*cols),c(ld*cols),
      c_offset(gm::common::padding(b*mods+size_t(cols)*sizeof(int16_t))) {}
  size_t bytes() const { return c_offset+c*mods*sizeof(int32_t); }
};
} // namespace epilogue

// The available bytes count only the B and product workspace, excluding
// the encoded A panel. One INT32 dot product is safe for this pitch limit.
inline bool can_fuse(int n,int rows,int cols,int pitch,size_t bytes) {
  if (pitch<n || pitch>65536 || pitch%32 || rows<1 || rows>8*65535 ||
      cols<1 || cols>65535 || n<1 || n>4096) return false;
  const epilogue::Layout l(n,rows,cols,pitch);
  return gm::common::use_grouped_crt(l.c) && l.bytes()<=bytes;
}

// Only for alpha=1, beta=0 and the 13-modulus response. The encoded A
// layout is unchanged at the library pitch. A custom pitch must be
// re-encoded at the original pitch before falling back to GEMMul8.
inline bool fused_half(cublasHandle_t h,int n,int q,int rows,int cols,int pitch,
                       const void* code,void* work,size_t capacity,
                       const double* trial,double* out,int tile,bool reuse_trial=false) {
  using namespace epilogue;
  if (!can_fuse(n,rows,cols,pitch,capacity)) return false;
  const Layout l(n,rows,cols,pitch);
  auto a=static_cast<const int8_t*>(code);
  auto b=static_cast<int8_t*>(work);
  auto c=reinterpret_cast<int32_t*>(b+l.c_offset);
  auto sa=reinterpret_cast<const int16_t*>(a+mods*l.a);
  auto sb=reinterpret_cast<int16_t*>(b+mods*l.b);
  gm::common::matptr_t<int8_t,false> rhs{b};
  // B lives at the same work address through all auxiliary panels of
  // a single response. A new response always starts with a fresh trial.
  if (!reuse_trial) gm::scaling::fast::scaling<double,i8,mods>(
      nullptr,CUBLAS_OP_N,CUBLAS_SIDE_RIGHT,n,cols,trial,n,rhs,pitch,l.b,sb);
  constexpr int one=1,zero=0;
  const auto status=cublasGemmStridedBatchedEx(
      h,CUBLAS_OP_T,CUBLAS_OP_N,int(l.ld),cols,pitch,&one,
      a,CUDA_R_8I,pitch,l.a,b,CUDA_R_8I,pitch,l.b,&zero,
      c,CUDA_R_32I,int(l.ld),l.c,mods,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT);
  if (status==CUBLAS_STATUS_NOT_SUPPORTED || status==CUBLAS_STATUS_INVALID_VALUE) return false;
  if (status!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("CASSCF batched INT8 multiply failed");
  dim3 grid((n+31)/32,(rows+tile-1)/tile,cols), block(32,8);
  if (tile==32) restore<32><<<grid,block>>>(c,sa,sb,out,n,q,rows,l.ld);
  else if (tile==16) restore<16><<<grid,block>>>(c,sa,sb,out,n,q,rows,l.ld);
  else restore<8><<<grid,block>>>(c,sa,sb,out,n,q,rows,l.ld);
  const auto err=cudaGetLastError();
  if (err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  return true;
}
} // namespace bagel::gpu::oz2
#else
namespace bagel::gpu::oz2 {
inline bool can_fuse(int,int,int,int,size_t) { return false; }
inline bool fused_half(cublasHandle_t,int,int,int,int,int,const void*,void*,size_t,const double*,double*,int,bool=false) {
  return false;
}
}
#endif
#endif
