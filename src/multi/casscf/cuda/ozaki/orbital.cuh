// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#if defined(BAGEL_CAS_LOAD_MMA) && defined(BAGEL_SOURCE_18)
#define BAGEL_CAS_ORBITAL_IMMA 1
namespace bagel::gpu::oz2::orbital {
// Each launch evaluates half the residues. Both halves use the scale
// computed for the full modulus count, followed by a single CRT. The
// 18-plane digit encoder also covers 14, whose scale can exceed 2^53.
template<int Count,int First> struct Encoder {
  static_assert(Count==14 || Count==18);
  static_assert(gm::common::table::log2P<i8,Count,false> < 70.f);
  using Value=dn18::Digits;
  __device__ static Value scale(double x,int shift) { return dn18::split(x,shift); }
  __device__ static void store(char4* dst,Value* v) {
    dn18::store<First,First+Count/2>(dst,32*8,v[0],v[1],v[2],v[3]);
  }
};

template<int N,int Count,int First> inline auto kernel() {
  return load_mma::multiply<32,N,true,N/8,true,0,Count/2,Encoder<Count,First>>;
}

template<int N,int Count=18>
inline bool supported(int n,int rows,int cols,size_t capacity) {
  constexpr int group=Count/2;
  if (n<256 || n>4096 || cols<1 || cols>N || rows<1 || rows>8*65535) return false;
  const int pitch=(n+31)/32*32;
  const size_t ld=gm::common::padding(size_t(n)*rows);
  const size_t bytes=gm::common::padding((size_t(pitch)*Count+sizeof(int16_t))*cols)
                     +Count*(size_t(pitch)*N+ld*cols);
  if (bytes>capacity || ld*cols>0xffffffffu/Count) return false;
  int device,limit;
  constexpr int shared=group*32*N;
  for (auto op:{kernel<N,Count,0>(),kernel<N,Count,group>()}) {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr,op)!=cudaSuccess || attr.binaryVersion<80 || attr.ptxVersion<80 ||
        attr.maxThreadsPerBlock<load_mma::block_threads(group) || cudaGetDevice(&device)!=cudaSuccess ||
        cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,device)!=cudaSuccess ||
        attr.sharedSizeBytes+shared>size_t(limit) ||
        cudaFuncSetAttribute(op,cudaFuncAttributeMaxDynamicSharedMemorySize,shared)!=cudaSuccess) {
      cudaGetLastError();
      return false;
    }
  }
  return true;
}

// The library returns [mu,P,i]. The direct route writes [P,i,mu].
__global__ void compare(const double* ref,const double* direct,int n,int rows,int cols,int* bad) {
  const int at=blockIdx.x*blockDim.x+threadIdx.x;
  if (at>=n*rows*cols) return;
  if (!isfinite(direct[at]) || direct[at]!=ref[at/(rows*cols)+n*(at%rows+rows*((at/rows)%cols))])
    atomicExch(bad,1);
}

template<int N,int Count=18>
inline void launch(int n,int q,int rows,int cols,const double* tri,const int16_t* shifts,int stride,
                   unsigned char* work,const double* trial,double* out,bool reuse) {
  constexpr int group=Count/2;
  const int pitch=(n+31)/32*32;
  const size_t ld=gm::common::padding(size_t(n)*rows);
  const size_t plane=size_t(pitch)*cols;
  auto b=reinterpret_cast<int8_t*>(work);
  auto sb=reinterpret_cast<int16_t*>(b+Count*plane);
  auto packed=b+gm::common::padding(Count*plane+cols*sizeof(int16_t));
  if (!reuse) {
    gm::common::matptr_t<int8_t,false> rhs{b};
    gm::scaling::fast::scaling<double,i8,Count>(
        nullptr,CUBLAS_OP_N,CUBLAS_SIDE_RIGHT,n,cols,trial,n,rhs,pitch,plane,sb);
    load_mma::pack_pairs<<<dim3(pitch/32,Count),N*2>>>(reinterpret_cast<unsigned*>(b),reinterpret_cast<uint4*>(packed),pitch,cols);
  }
  auto residual=packed+size_t(Count)*pitch*N;
  constexpr int threads=load_mma::block_threads(group);
  for (int first : {0,group}) {
    auto op=first ? kernel<N,Count,group>() : kernel<N,Count,0>();
    auto rhs=reinterpret_cast<uint2*>(packed+size_t(first)*pitch*N);
    auto dots=reinterpret_cast<unsigned*>(residual+size_t(first)*ld*cols);
    op<<<(n*rows+31)/32,threads,group*32*N>>>(tri,shifts,rhs,dots,n,n*rows,cols,pitch,stride,ld,imul::Divisors(first,group));
  }
  imul::restore<8,Count><<<dim3((n+31)/32,(rows+7)/8,cols),dim3(32,8)>>>(residual,shifts,sb,out,n,q,rows,ld);
}

using Kernel=decltype(&launch<32>);
template<int Count> inline Kernel select(int n,int rows,int cols,size_t capacity) {
  if (cols<=32) return supported<32,Count>(n,rows,cols,capacity) ? launch<32,Count> : nullptr;
  if (cols<=64) return supported<64,Count>(n,rows,cols,capacity) ? launch<64,Count> : nullptr;
  return supported<96,Count>(n,rows,cols,capacity) ? launch<96,Count> : nullptr;
}
} // namespace bagel::gpu::oz2::orbital
#endif
