// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#if defined(BAGEL_GEMMUL8_PACKED) && __has_include(<../src/oz2/scaling/fast/scaling_fast_declaration.hpp>)
#define BAGEL_SOURCE_18 1
#include <stdexcept>
#include <../src/oz2/scaling/fast/scaling_fast_declaration.hpp>
namespace bagel::gpu::oz2::dn18 {
// The scale caps the magnitude below 2^70. Truncate the scaled FP64
// number exactly and bias its high byte by 128 for unsigned DP4A.
struct Digits {unsigned lo,hi,top;};
__device__ __forceinline__ Digits split(double x,int s) {
  static_assert(gm::common::table::log2P<i8,18,false> < 70.f);
  const auto word=static_cast<unsigned long long>(__double_as_longlong(x));
  const int exp=int((word>>52)&2047u);
  const int delta=exp+s-1075;
  const unsigned long long sig=(word&((1ull<<52)-1))|(1ull<<52);
  const int left=max(0,min(18,delta));
  const unsigned long long mag=(sig>>min(63,max(0,-delta)))<<left;
  const unsigned high=unsigned((sig>>(63-left))>>1);
  const bool negative=bool(word>>63);
  const unsigned long long bits=negative ? -mag : mag;
  const unsigned top=negative ? 128u-high-unsigned(mag!=0) : 128u+high;
  return {unsigned(bits),unsigned(bits>>32),top};
}

template<unsigned I>
__device__ __forceinline__ signed char residue(Digits d) {
  if constexpr (I==0) {
    return static_cast<signed char>(d.lo);
  } else {
    using T=gm::mod::int8_dot_traits<I,false>;
    constexpr unsigned p=T::p,r64=T::r32*T::r32%p;
    constexpr unsigned bias=(p-(128*r64)%p)%p;
    // The bias cancels the extra 128 in the top digit. For odd p the
    // quarter-unit offset dominates reciprocal error and stays inside
    // the centered residue interval, including both extreme residues.
    constexpr unsigned inv=unsigned(((1ull<<32)+p/2)/p);
    static_assert((p&1) && (T::biased_mant64_max+255ull*r64+bias+2)*p<(1ull<<30));
    unsigned t=gm::mod::dot4_u8(d.hi,T::weight_hi,d.top*r64+bias);
    unsigned a=gm::mod::dot4_u8(d.lo,T::weight_lo,t);
    return static_cast<signed char>(__mulhi(int(a*inv+inv/4),int(p)));
  }
}
template<unsigned I=0,unsigned End=18>
__device__ __forceinline__ void store(char4* out,size_t plane,Digits a,Digits b,Digits c,Digits d) {
  *out=make_char4(residue<I>(a),residue<I>(b),residue<I>(c),residue<I>(d));
  if constexpr (I+1<End) store<I+1,End>(out+plane,plane,a,b,c,d);
}

__global__ void pack(const double* __restrict__ x,int ld,int m,int k,int pitch,
                     char4* __restrict__ out,size_t plane,const int16_t* __restrict__ shifts) {
  // Advance along K first. Neighboring CTAs finish adjacent segments of
  // all 18 output planes while the same rows are still in cache.
  __shared__ double tile[64][33];
  const int t=threadIdx.x, ri=(blockIdx.y+blockIdx.z*gridDim.y)*32, ki=blockIdx.x*64;
  if (ri>=m) return;
  {
    const int i=ri+t%32;
#pragma unroll
    for(int j=t/32;j<64;j+=16)
      tile[j][t%32]=(i<m && ki+j<k) ? x[size_t(ki+j)*ld+i] : 0.;
    __syncthreads();
  }
  const int r=t/16,i=ri+r,base=4*(t%16);
  if (i>=m || ki+base>=pitch) return;
  int s=-shifts[i];
  Digits v[4];
#pragma unroll
  for(int j=0;j<4;++j) v[j]=split(tile[base+j][r],s);
  store(out+size_t(i)*(pitch/4)+(ki+base)/4,plane/4,v[0],v[1],v[2],v[3]);
}

inline void encode(const double* x,int ld,int m,int k,int pitch,
                   unsigned char* data,int16_t* saved,bool ready) {
  const size_t plane=gm::common::padding(m)*pitch;
  auto shifts=reinterpret_cast<int16_t*>(data+18*plane);
  if (ready) {
    auto err=cudaMemcpyAsync(shifts,saved,m*sizeof(int16_t),cudaMemcpyDeviceToDevice);
    if(err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  } else {
    gm::scaling::fast::calc_sft_rowwise_launch<double,i8,18,CUBLAS_FILL_MODE_FULL,CUBLAS_DIAG_NON_UNIT>(
        nullptr,m,k,x,ld,shifts,reinterpret_cast<double*>(data));
    auto err=cudaMemcpyAsync(saved,shifts,m*sizeof(int16_t),cudaMemcpyDeviceToDevice);
    if(err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  }
  // Large skinny panels can exceed CUDA's 65535-block grid.y limit.
  const int rows=(m+31)/32, pages=(rows+65534)/65535;
  dim3 grid((pitch+63)/64,(rows+pages-1)/pages,pages);
  auto out=reinterpret_cast<char4*>(data);
  pack<<<grid,512>>>(x,ld,m,k,pitch,out,plane,shifts);
}

__global__ void compare(const unsigned* lhs,const unsigned* rhs,int rows,
                        int pitch4,int plane4,int* fail) {
  int t=blockIdx.x*blockDim.x+threadIdx.x;
  if (t<rows*pitch4) {
    for (int i=0;i<18;++i) if (lhs[i*plane4+t]!=rhs[i*plane4+t]) atomicExch(fail,1);
  }
  if (t<rows && reinterpret_cast<const int16_t*>(lhs+18*plane4)[t]!=
                reinterpret_cast<const int16_t*>(rhs+18*plane4)[t]) atomicExch(fail,1);
}
} // namespace bagel::gpu::oz2::dn18
#endif
