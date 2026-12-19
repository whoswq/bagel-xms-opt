// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Fast real INT8 transform for the occupied RHF subspace. Reuse the
// immutable row exponents from the initial (fractional) Fock build.
#if defined(BAGEL_GEMMUL8_PACKED) && __has_include(<../src/oz2/undo_scaling/final_reduction.hpp>) && \
    __has_include(<../src/oz2/undo_scaling/rescale.hpp>) && \
    __has_include(<../src/oz2/scaling/fast/scaling_fast_declaration.hpp>)
#define BAGEL_RHF_IMMA 1
#include "int8_mma.cuh"
#include <../src/oz2/scaling/fast/scaling_fast_declaration.hpp>

namespace bagel::gpu::oz2::rhf_half {
constexpr int mods=12;
inline int pitch(int n) { return ((n+31)/32)*32; }
inline size_t rhs_bytes(int n, int padded) {
  return size_t(pitch(n))*mods*padded + gm::common::padding(padded*sizeof(int16_t));
}

template<int N, int Strip>
inline bool supported() {
  auto op=load_mma::multiply<32,N,true,N/8,true,Strip,mods>;
  cudaFuncAttributes attr{};
  constexpr int bytes=mods*32*N;
  if (cudaFuncGetAttributes(&attr,op)!=cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (attr.binaryVersion<80 || attr.ptxVersion<80 || attr.maxThreadsPerBlock<mods*32) return false;
  int device, capacity;
  if (cudaGetDevice(&device)!=cudaSuccess ||
      cudaDeviceGetAttribute(&capacity,cudaDevAttrMaxSharedMemoryPerBlockOptin,device)!=cudaSuccess ||
      attr.sharedSizeBytes+bytes>size_t(capacity) ||
      cudaFuncSetAttribute(op,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

// One RHS per SCF iteration. The B exponents precede its IMMA fragments.
inline void prepare(int n,int cols,int padded,const double* coeff,void* work,void* rhs) {
  const int ld=pitch(n);
  gm::common::matptr_t<int8_t,false> b{static_cast<int8_t*>(work)};
  gm::scaling::fast::scaling<double,i8,mods>(
      nullptr,CUBLAS_OP_N,CUBLAS_SIDE_RIGHT,n,cols,coeff,n,b,ld,size_t(ld)*cols,static_cast<int16_t*>(rhs));
  auto fragments=reinterpret_cast<uint4*>(static_cast<char*>(rhs)+gm::common::padding(padded*sizeof(int16_t)));
  load_mma::pack_pairs<<<dim3(ld/32,mods),padded*2>>>(static_cast<unsigned*>(work),fragments,ld,cols);
}

template<int N,int Strip>
inline void direct(int n,int rows,int cols,const double* tri,int stride,const int* map,
                   const int16_t* shifts,const void* rhs,double* out) {
  constexpr int U=32/Strip;
  const auto b=reinterpret_cast<const uint2*>(static_cast<const char*>(rhs)+gm::common::padding(N*sizeof(int16_t)));
  dim3 grid((n+U-1)/U,(rows+Strip-1)/Strip);
  load_mma::FinalOutput dst{out,static_cast<const int16_t*>(rhs),rows,rows,map};
  load_mma::multiply<32,N,true,N/8,true,Strip,mods><<<grid,mods*32,mods*32*N>>>(
      tri,shifts,b,dst,n,n*rows,cols,pitch(n),stride,0,imul::Divisors{});
}
} // namespace bagel::gpu::oz2::rhf_half
#endif
