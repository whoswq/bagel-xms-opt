// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#if defined(BAGEL_CAS_LOAD_MMA) && defined(BAGEL_SOURCE_18)
#define BAGEL_CAS_ORBITAL_IMMA 1
namespace bagel::gpu::oz2::orbital {
// Split the orbital transform across two groups of nine modulus warps.
// This keeps the same 32xN IMMA tiles as RHF without requiring eighteen
// warps' accumulators in a single block. Both groups use the full 18-plane
// scaling. Only their byte residues cross global memory before CRT.
constexpr int count=18, group=count/2;
template<int First> struct Encoder {
  using Value=dn18::Digits;
  __device__ static Value scale(double x,int shift) { return dn18::split(x,shift); }
  __device__ static void store(char4* dst,Value* v) {
    dn18::store<First,First+group>(dst,32*8,v[0],v[1],v[2],v[3]);
  }
};

template<int N,int First> inline auto kernel() {
  return load_mma::multiply<32,N,true,N/8,true,0,group,Encoder<First>>;
}

template<int N>
inline bool supported(int n,int rows,int cols,size_t capacity) {
  if (n<256 || n>4096 || cols<1 || cols>N || rows<1 || rows>8*65535) return false;
  const int pitch=(n+31)/32*32;
  const size_t ld=gm::common::padding(size_t(n)*rows);
  const size_t bytes=gm::common::padding((size_t(pitch)*count+sizeof(int16_t))*cols)
                     +count*(size_t(pitch)*N+ld*cols);
  if (bytes>capacity || ld*cols>0xffffffffu/count) return false;
  int device,limit;
  constexpr int shared=group*32*N;
  for (auto op:{kernel<N,0>(),kernel<N,group>()}) {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr,op)!=cudaSuccess || attr.binaryVersion<80 || attr.ptxVersion<80 ||
        attr.maxThreadsPerBlock<group*32 || cudaGetDevice(&device)!=cudaSuccess ||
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

template<int N>
inline void launch(int n,int q,int rows,int cols,const double* tri,const int16_t* shifts,int stride,
                   unsigned char* work,const double* trial,double* out,bool reuse) {
  const int pitch=(n+31)/32*32;
  const size_t ld=gm::common::padding(size_t(n)*rows);
  const size_t plane=size_t(pitch)*cols;
  auto b=reinterpret_cast<int8_t*>(work);
  auto sb=reinterpret_cast<int16_t*>(b+count*plane);
  auto packed=b+gm::common::padding(count*plane+cols*sizeof(int16_t));
  if (!reuse) {
    gm::common::matptr_t<int8_t,false> rhs{b};
    gm::scaling::fast::scaling<double,i8,count>(
        nullptr,CUBLAS_OP_N,CUBLAS_SIDE_RIGHT,n,cols,trial,n,rhs,pitch,plane,sb);
    load_mma::pack_pairs<<<dim3(pitch/32,count),N*2>>>(reinterpret_cast<unsigned*>(b),reinterpret_cast<uint4*>(packed),pitch,cols);
  }
  auto residual=packed+size_t(count)*pitch*N;
  constexpr int threads=group*32;
  for (int first : {0,group}) {
    auto op=first ? kernel<N,group>() : kernel<N,0>();
    auto rhs=reinterpret_cast<uint2*>(packed+size_t(first)*pitch*N);
    auto dots=reinterpret_cast<unsigned*>(residual+size_t(first)*ld*cols);
    op<<<(n*rows+31)/32,threads,threads*N>>>(tri,shifts,rhs,dots,n,n*rows,cols,pitch,stride,ld,imul::Divisors(first,group));
  }
  imul::restore<8,count><<<dim3((n+31)/32,(rows+7)/8,cols),dim3(32,8)>>>(residual,shifts,sb,out,n,q,rows,ld);
}
} // namespace bagel::gpu::oz2::orbital
#endif
