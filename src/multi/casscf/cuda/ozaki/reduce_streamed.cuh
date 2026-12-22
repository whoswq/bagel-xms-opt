// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Included inside bagel::gpu::oz2::reduction. Each 32-row block forms
// signed residues in shared memory and consumes them with one warp per modulus.
// Only the partial integer products are written to global memory.
// Keep the warps' B fragments adjacent for each K step. Each lane
// consumes two packed words, from the low and high halves of K=32.
namespace streamed {
constexpr int pitch=65536, chunks=pitch/32;

template<int mods>
__global__ void pack(const unsigned* raw,uint2* dst,int cols) {
  unsigned lane=threadIdx.x%32,j=threadIdx.x/32,col=j*8+lane/4;
  unsigned k=blockIdx.x, mod=blockIdx.y;
  const unsigned part=k/1024;
  size_t at=size_t((part*mods+mod)*cols+col)*8192+(k%1024)*8+lane%4;
  dst[(k*mods+mod)*blockDim.x+threadIdx.x]=
      col<cols ? make_uint2(raw[at],raw[at+4]) : make_uint2(0,0);
}

// A persistent B needs no split buffer. Each warp handles four columns
// of the same K step and writes 32 contiguous char4s per modulus.
template<int mods>
__global__ void encode_fragments(const double* __restrict__ y, int depth, int cols,
                                 const int16_t* __restrict__ shifts, char4* __restrict__ dst) {
  const unsigned t=threadIdx.x, col=blockIdx.y*32+t/8;
  const unsigned k=blockIdx.x*32+4*((t/2)%4)+16*(t%2);
  const unsigned stride=gridDim.y*256;
  auto out=dst+size_t(blockIdx.x)*mods*stride+blockIdx.y*256+t;
  if (col>=cols) {
#pragma unroll
    for (int i=0;i<mods;++i) out[i*stride]=make_char4(0,0,0,0);
    return;
  }
  const int shift=-shifts[col];
  auto v=y+size_t(col)*depth+k;
  encode_four<mods>(out,stride,v,shift);
}
template<int mods,int N,int Ahead=3>
__global__ __launch_bounds__(mods*32,1) void multiply(const double* __restrict__ x,int depth,int rows,int cols,
                             const int16_t* __restrict__ shifts,const uint2* __restrict__ b,
                             int* __restrict__ prod,int ld) {
  static_assert(mods==14 || mods==18);
  __shared__ unsigned plane[2][mods][32*8];
  const unsigned t=threadIdx.x, warp=t/32, lane=t%32;
  const unsigned first=blockIdx.x*32, row=first+t/8;
  const unsigned r=lane/4, s=lane%4;
  const bool active=t<256 && row<rows;
  int shift=active ? -int(shifts[row]) : 0;
  const unsigned span=chunks/gridDim.y, k0=blockIdx.y*span;
#if __CUDA_ARCH__ >= 800
  const double* src=x+(active ? size_t(row)*depth+(t%8)*4+k0*32 : 0);
#endif
  __shared__ __align__(16) double stage[256][4];
  auto fetch=[&](unsigned base) {
#if __CUDA_ARCH__ >= 800
#pragma unroll
    for (unsigned j=0;j<4;j+=2) {
      const unsigned addr=unsigned(__cvta_generic_to_shared(&stage[t][j]));
      asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::
                   "r"(addr), "l"(src+base+j), "r"(active ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
  };
  if (t<256) fetch(0);
  int acc[N/8][2][4]={};
  for (unsigned k=0;k<span;++k) {
    const unsigned slot=k&1;
    const uint2* rhsbase=b+((k0+k)*mods+warp)*(N*4)+lane;
    uint2 early[Ahead ? Ahead : 1];
#pragma unroll
    for (int j=0;j<Ahead;++j) early[j]=__ldg(rhsbase+j*32);
    if (t<256) {
      dn18::Digits v[4];
#if __CUDA_ARCH__ >= 800
      asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
#pragma unroll
      for (unsigned j=0;j<4;++j) v[j]=dn18::split(stage[t][j],shift);
      if (k+1<span) fetch((k+1)*32);
      dn18::store<0,mods>(reinterpret_cast<char4*>(&plane[slot][0][0])+(t ^ ((t&32)>>3)),256,v[0],v[1],v[2],v[3]);
    }
    __syncthreads();
    unsigned a[2][4];
#pragma unroll
    for (int i=0;i<2;++i) {
      int at=(i*16+r)*8+(s^(r&4));
      a[i][0]=plane[slot][warp][at];    a[i][1]=plane[slot][warp][at+64];
      a[i][2]=plane[slot][warp][at^4];  a[i][3]=plane[slot][warp][(at+64)^4];
    }
#pragma unroll
    for (int j=0;j<N/8;++j) {
      const uint2 rhs=j<Ahead ? early[j] : rhsbase[j*32];
#pragma unroll
      for (int i=0;i<2;++i) load_mma::mma(acc[j][i],a[i],rhs.x,rhs.y);
    }
  }
  auto dst=prod+size_t(blockIdx.y*mods+warp)*ld*cols+first;
#pragma unroll
  for (int j=0;j<N/8;++j) {
#pragma unroll
    for (int e=0;e<2;++e) {
      const int col=j*8+2*s+e;
      if (col<cols) {
        int* p=dst+col*ld+r;
        p[0]=acc[j][0][e]; p[8]=acc[j][0][e+2];
        p[16]=acc[j][1][e]; p[24]=acc[j][1][e+2];
      }
    }
  }
}
// Use the kernel's actual occupancy to supply two and four waves of
// blocks. Splitting is exact because the complete dot fits in INT32.
template<int mods,int N>
inline int occupancy() {
  cudaFuncAttributes attr{};
  int blocks=0;
  if (cudaFuncGetAttributes(&attr,multiply<mods,N>)!=cudaSuccess ||
      attr.binaryVersion<80 || attr.ptxVersion<80 || attr.maxThreadsPerBlock<int(mods*32) ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,multiply<mods,N>,mods*32,0)!=cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return blocks;
}

struct Route {
  bool planned=false;
  int parts=0;
  size_t hits=0;
  static size_t packed_bytes(int cols,int mods) {
    return size_t(mods)*pitch*((cols+31)/32*32);
  }
  static size_t cache_bytes(int cols,int mods) {
    return gm::common::padding(packed_bytes(cols,mods)+2*cols);
  }
  template<int mods>
  static void prepare_packed(const double* y,int depth,int cols,int8_t* b) {
    auto shifts=reinterpret_cast<int16_t*>(b+packed_bytes(cols,mods));
    split_norm<mods><<<cols,256>>>(y,depth,shifts);
    encode_fragments<mods><<<dim3(chunks,(cols+31)/32),256>>>(y,depth,cols,shifts,reinterpret_cast<char4*>(b));
  }
  static bool fits(const Layout& l,int cols,int parts,size_t capacity) {
    const int mods=l.mods;
    if ((mods!=14 && mods!=18) || parts<1 || parts>chunks || chunks%parts ||
        cols<1 || cols>96 || l.pitch!=pitch) return false;
    const size_t frag=packed_bytes(cols,mods);
    const size_t partial=sizeof(int32_t)*size_t(parts)*l.c;
    return partial<=l.a && gm::common::padding(2*l.ld)+frag+mods*partial<=capacity;
  }

  template<int mods>
  static void run(const Layout& l,int rows,int cols,int depth,double alpha,const double* x,
                  double beta,double* out,unsigned char* work,const int8_t* b,int parts,bool cached=false) {
    const size_t bytes=gm::common::padding(2*l.ld);
    const unsigned padded=(cols+31)/32*32;
    const size_t frag=packed_bytes(cols,mods);
    auto shifts=reinterpret_cast<int16_t*>(work);
    auto packed=reinterpret_cast<uint2*>(work+bytes);
    auto prod=reinterpret_cast<int32_t*>(work+bytes+frag);
    auto sb=reinterpret_cast<const int16_t*>(b+(cached ? frag : mods*l.b));
    split_norm<mods><<<rows,256>>>(x,depth,shifts);
    if (!cached) pack<mods><<<dim3(chunks,mods),padded*4>>>(reinterpret_cast<const unsigned*>(b),packed,cols);
    const uint2* fragments=cached ? reinterpret_cast<const uint2*>(b) : packed;
    const dim3 grid(l.ld/32,parts);
    if (padded==32) multiply<mods,32><<<grid,mods*32>>>(x,depth,rows,cols,shifts,fragments,prod,l.ld);
    else if (padded==64) multiply<mods,64><<<grid,mods*32>>>(x,depth,rows,cols,shifts,fragments,prod,l.ld);
    else multiply<mods,96><<<grid,mods*32>>>(x,depth,rows,cols,shifts,fragments,prod,l.ld);
    restore<mods,0><<<dim3((rows+127)/128,cols),128>>>(prod,shifts,sb,out,rows,cols,l.ld,alpha,beta,parts);
  }

  template<int mods,class Timer,class Log>
  bool apply(cublasHandle_t h,int sm,int rows,int cols,int depth,double alpha,const double* x,
             const double* y,double beta,double* out,unsigned char* work,size_t capacity,
             unsigned char* cache,bool ready,double* scratch,size_t count,Log& log,
             size_t available=0,bool* packed=nullptr) {
    if ((planned && !parts) || depth%2 || depth<pitch || cols>96 || rows<1 ||
        reinterpret_cast<uintptr_t>(x)%16) return false;
    const Layout l(rows,cols,pitch,mods);
    if (available && available<l.bytes_b) return false;
    const auto w=reinterpret_cast<uintptr_t>(work), c=reinterpret_cast<uintptr_t>(cache);
    if (!cache || !work || (c>=w ? c-w<capacity : w-c<(available ? available : l.bytes_b)))
      return false;
    auto b=reinterpret_cast<int8_t*>(cache);
    const bool keep=packed && available>=cache_bytes(cols,mods);
    auto prepare=[&](bool want_packed) {
      if (ready && want_packed==bool(packed && *packed)) return;
      if (want_packed) prepare_packed<mods>(y,depth,cols,b);
      else split_encode<mods>(y,depth,cols,cols,b,reinterpret_cast<int16_t*>(b+mods*l.b));
      if (packed) *packed=want_packed;
      ready=true;
    };
    if (planned) {
      if (!fits(l,cols,parts,capacity)) return false;
      prepare(keep);
      run<mods>(l,rows,cols,depth,alpha,x,beta,out,work,b,parts,keep);
      ++hits;
      return true;
    }
    // Probe on a real first term-2 tile. The ordinary result is retained.
    if (beta!=0.) return false;
    planned=true;
    const size_t size=size_t(rows)*cols;
    if (size>count || !l.valid(capacity,2)) return false;
    const int blocks=cols<=32 ? occupancy<mods,32>() : (cols<=64 ? occupancy<mods,64>() : occupancy<mods,96>());
    if (!blocks) return false;
    int base=1;
    while (base<chunks && base*(l.ld/32)<2*blocks*sm) base*=2;
    if (!fits(l,cols,base,capacity)) return false;
    prepare(false);
    Timer start,stop;
    start.record();
    if (!product<mods>(h,rows,cols,pitch,depth,alpha,x,y,beta,out,work,nullptr,cache,
                 false,true,2,capacity)) return false;
    stop.record();
    auto check=[](cudaError_t e) {
      if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    };
    check(cudaEventSynchronize(stop.t));
    const float normal=stop.since(start);
    prepare(keep);
    float best=normal;
    for (int p : {base,base*2}) {
      if (!fits(l,cols,p,capacity)) continue;
      start.record();
      run<mods>(l,rows,cols,depth,alpha,x,beta,scratch,work,b,p,keep);
      stop.record();
      auto flag=reinterpret_cast<int*>(work);
      check(cudaMemsetAsync(flag,0,sizeof(int)));
      compare<<<(size+255)/256,256>>>(out,scratch,size,flag);
      check(cudaGetLastError());
      int mismatch=0;
      check(cudaMemcpy(&mismatch,flag,sizeof(int),cudaMemcpyDeviceToHost));
      float elapsed=stop.since(start);
      if (!mismatch && elapsed>0 && elapsed<best) {
        parts=p;
        best=elapsed;
      }
      log << "  CUDA_CAS_STREAM_REDUCE mods=" << mods << " parts=" << p << " active_blocks=" << blocks
          << " regular_ms=" << normal << " direct_ms=" << elapsed
          << " mismatch=" << mismatch << " best_parts=" << parts << " packed_rhs=" << keep << '\n';
    }
    if (!parts) prepare(false);
    return true;
  }
};
} // namespace streamed
