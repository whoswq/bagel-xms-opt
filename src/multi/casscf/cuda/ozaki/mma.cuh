// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// 13-modulus half transform. Each CTA generates both the encoded AO
// tile and its products. The shared-RHS path can also finish CRT in the same CTA.
#if defined(BAGEL_CAS_FUSED_EPILOGUE) && __has_include(<../src/oz2/undo_scaling/final_reduction.hpp>)
#define BAGEL_CAS_LOAD_MMA 1
#include <src/gpu/int8_mma.cuh>
namespace bagel::gpu::oz2 {
namespace imul {
template<int Tile,int Count=mods>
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

namespace load_mma {

template<int N,bool Async=false,int Prefetch=0,bool Shared=false,int Strip=0> inline bool supported(int* resident=nullptr) {
  cudaFuncAttributes attr{};
  auto op=multiply<32,N,Async,Prefetch,Shared,Strip>;
  if (cudaFuncGetAttributes(&attr,op)!=cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (attr.binaryVersion<80 || attr.ptxVersion<80 || attr.maxThreadsPerBlock<416) return false;
  if constexpr (Shared) {
    int device,capacity;
    if (cudaGetDevice(&device)!=cudaSuccess ||
        cudaDeviceGetAttribute(&capacity,cudaDevAttrMaxSharedMemoryPerBlockOptin,device)!=cudaSuccess ||
        attr.sharedSizeBytes+rhs_bytes(N)>size_t(capacity) ||
        cudaFuncSetAttribute(op,cudaFuncAttributeMaxDynamicSharedMemorySize,rhs_bytes(N))!=cudaSuccess) {
      cudaGetLastError();
      return false;
    }
  }
  if (resident && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      resident,op,416,Shared ? rhs_bytes(N) : 0)!=cudaSuccess || !*resident)) {
    cudaGetLastError();
    return false;
  }
  return true;
}

inline int columns(int cols) {
  if (cols<=32) return supported<32>() ? 32 : 0;
  if (cols<=64) return supported<64>() ? 64 : 0;
  return cols<=96 && supported<96>() ? 96 : 0;
}

inline size_t scratch(int n,int b,int cols,int pitch,int padded) {
  const epilogue::Layout l(n,b,cols,pitch);
  return l.c_offset+size_t(13)*pitch*padded+13*l.c;
}

// The default stream produces residues. CRT consumes them in order on
// a second stream. A slot can be recycled only after that CRT completes.
// Both slots belong to the existing workspace and share the packed trial.
class Pipeline {
  cudaStream_t stream=nullptr;
  cudaEvent_t ready=nullptr, done[2]={};
  size_t stride;
  int step=0;
  static void require(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
  }
public:
  explicit Pipeline(size_t bytes):stride(bytes) {}
  Pipeline(const Pipeline&)=delete;
  Pipeline& operator=(const Pipeline&)=delete;
  ~Pipeline() {
    for (auto e:done) if (e) cudaEventDestroy(e);
    if (ready) cudaEventDestroy(ready);
    if (stream) cudaStreamDestroy(stream);
  }
  bool open() {
    if (cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess &&
        cudaEventCreateWithFlags(&ready,cudaEventDisableTiming)==cudaSuccess &&
        cudaEventCreateWithFlags(&done[0],cudaEventDisableTiming)==cudaSuccess &&
        cudaEventCreateWithFlags(&done[1],cudaEventDisableTiming)==cudaSuccess) return true;
    cudaGetLastError();
    return false;
  }
  size_t acquire() {
    if (step>=2) require(cudaStreamWaitEvent(nullptr,done[step%2]));
    return (step%2)*stride;
  }
  cudaStream_t consume() {
    require(cudaEventRecord(ready));
    require(cudaStreamWaitEvent(stream,ready));
    return stream;
  }
  void release() {
    require(cudaEventRecord(done[step%2],stream));
    ++step;
  }
  void finish() {
    if (step) require(cudaStreamWaitEvent(nullptr,done[(step-1)%2]));
    step=0;
  }
};

template<int N,bool Async=false,int Prefetch=0,bool Shared=false,int Strip=0>
inline void launch(int n,int q,int rows,int cols,int pitch,const double* tri,
                   const int16_t* shifts,int stride,unsigned char* work,
                   const double* trial,double* out,bool reuse,Pipeline* pipe=nullptr) {
  using namespace epilogue;
  const Layout l(n,rows,cols,pitch);
  auto b=reinterpret_cast<int8_t*>(work);
  auto sb=reinterpret_cast<int16_t*>(b+mods*l.b);
  auto packed=reinterpret_cast<uint2*>(b+l.c_offset);
  if (!reuse) {
    gm::common::matptr_t<int8_t,false> rhs{b};
    gm::scaling::fast::scaling<double,i8,mods>(
        nullptr,CUBLAS_OP_N,CUBLAS_SIDE_RIGHT,n,cols,trial,n,rhs,pitch,l.b,sb);
    if constexpr (Shared)
      pack_pairs<<<dim3(pitch/32,mods),N*2>>>(reinterpret_cast<unsigned*>(b),reinterpret_cast<uint4*>(packed),pitch,cols);
    else
      pack<<<dim3(pitch/32,mods),N*4>>>(reinterpret_cast<unsigned*>(b),packed,pitch,cols);
  }
  if constexpr (Strip) {
    constexpr unsigned U=32/Strip;
    dim3 grid((n+U-1)/U,(rows+Strip-1)/Strip);
    multiply<32,N,Async,Prefetch,Shared,Strip><<<grid,mods*32,rhs_bytes(N)>>>(
        tri,shifts,packed,FinalOutput{out,sb,q,rows},n,n*rows,cols,pitch,stride,l.ld,imul::Divisors{});
  } else {
    auto residues=b+l.c_offset+size_t(mods)*pitch*N;
    if (pipe) residues+=pipe->acquire();
    multiply<32,N,Async,Prefetch,Shared,Strip><<<(n*rows+31)/32,mods*32,Shared ? rhs_bytes(N) : 0>>>(tri,shifts,packed,
        reinterpret_cast<unsigned*>(residues),n,n*rows,cols,pitch,stride,l.ld,imul::Divisors{});
    auto stream=pipe ? pipe->consume() : nullptr;
    imul::restore<8><<<dim3((n+31)/32,(rows+7)/8,cols),dim3(32,8),0,stream>>>(residues,shifts,sb,out,n,q,rows,l.ld);
    if (pipe) pipe->release();
  }
}
} // namespace load_mma
} // namespace bagel::gpu::oz2
#endif
