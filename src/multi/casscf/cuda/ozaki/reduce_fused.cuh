// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Include after epilogue.cuh. Same grouped integer reconstruction, but
// the two transposed reductions do not need the half-transform permutation.
#if defined(BAGEL_CAS_FUSED_EPILOGUE)
#define BAGEL_CAS_REDUCE_FUSED 1
#include <src/gpu/cas_fast_encode.cuh>
namespace bagel::gpu::oz2 {
namespace reduction {
using epilogue::mods;
struct Layout {
  int ld,pitch;
  size_t a,b,c,bytes_a,bytes_b;
  Layout(int rows,int cols,int k):
      ld((rows+31)/32*32), pitch((k+63)/64*64),
      a(size_t(ld)*pitch),b(size_t(cols)*pitch),c(size_t(ld)*cols),
      bytes_a(gm::common::padding(a*mods+2*ld)),
      bytes_b(gm::common::padding(b*mods+2*cols)) {}
  bool valid(size_t space,unsigned parts=1) const {
    return gm::common::use_grouped_crt(c) && bytes_a+bytes_b+parts*sizeof(int32_t)*mods*c<=space;
  }
  // Compare the multiply and reconstruction for a cached A tile.
  // B scaling and reading the unpadded output are common to both paths.
  double estimate(const plan::Hardware& h,int rows,int cols,bool compact) const {
    const double m=compact ? ld : gm::common::padding(rows);
    const double products=m*cols;
    const double bytes=mods*((m+cols)*pitch+4.*products);
    return plan::roof_ms(h,bytes,2.*mods*products*pitch,h.int8,compact ? 1 : 4)
         + plan::roof_ms(h,4.*mods*products,0,0,compact ? 1 : 4);
  }
};
// Split only a complete INT8 contraction. The 256-thread GEMMul8 norm
// over the original row fixes the exponent for both halves. Pack as
// [half][modulus][row][k/2], with no increase in cached operand sizes.
__global__ void split_norm(const double* __restrict__ src,int depth,int16_t* shifts) {
  __shared__ double partial[32];
  gm::scaling::fast::calc_sft_colwise<double,i8,mods,CUBLAS_FILL_MODE_FULL,CUBLAS_DIAG_NON_UNIT>(
      65536,src+size_t(blockIdx.x)*depth,shifts,partial);
}
__global__ void split_pack(const double* __restrict__ src,int depth,int ld,
                           char4* __restrict__ bytes,const int16_t* __restrict__ shifts) {
  constexpr unsigned span=65536/2;
  const unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
  const unsigned row=blockIdx.y, part=blockIdx.z;
  const int shift=-shifts[row];
  const double* v=src+size_t(row)*depth+span*part+4*j;
  const size_t stride=size_t(ld)*(span/4);
  cas13::store(bytes+stride*part*mods+size_t(row)*(span/4)+j,stride,
      cas13::scaled(v[0],shift),cas13::scaled(v[1],shift),
      cas13::scaled(v[2],shift),cas13::scaled(v[3],shift));
}
inline void split_encode(const double* src,int depth,int rows,int ld,int8_t* dst,int16_t* shifts) {
  split_norm<<<rows,256>>>(src,depth,shifts);
  split_pack<<<dim3(65536/(2*4*256),rows,2),256>>>(src,depth,ld,reinterpret_cast<char4*>(dst),shifts);
}
// Require identical results for the pilot. Only the status is copied.
__global__ void compare(const double* a,const double* b,int count,int* mismatch) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<count && (a[i]!=b[i] || !isfinite(a[i]))) atomicExch(mismatch,1);
}
// Each consumer needs only one integer from every modulus. Sum its K
// partitions locally before CRT. All partial sums are bounded by
// 65536*128^2 = 2^30, so even cancellation cannot overflow INT32.
// Parts=0 is the runtime split count chosen for streamed reductions.
template<int Parts=1>
__global__ void restore(const int32_t* products,const int16_t* sa,const int16_t* sb,
                        double* out,int rows,int cols,unsigned ld,double alpha,double beta,
                        int parts=1) {
  unsigned x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y;
  if (x>=rows) return;
  const unsigned at=x+y*ld, stride=ld*cols;
  auto value=[&] {
    if constexpr (Parts==1)
      return epilogue::Tree::reconstruct(epilogue::Products{products,at,stride});
    else {
      int32_t sum[mods]={};
      for (int j=0;j<(Parts ? Parts : parts);++j) {
#pragma unroll
        for (unsigned i=0;i<mods;++i)
          sum[i]+=products[at+size_t(j*mods+i)*stride];
      }
      return epilogue::Tree::reconstruct(epilogue::Products{sum,0,1});
    }
  }();
  constexpr auto modulus=epilogue::Tree::modulus;
  const double v=gm::undo_scaling::crt::centered_double(value.re,modulus);
  const double z=gm::undo_scaling::rescale_crt<double>(v,int(sa[x])+int(sb[y]));
  const size_t idx=x+size_t(rows)*y;
  out[idx]=beta==0 ? alpha*z : alpha*z+beta*out[idx];
}
inline bool product(cublasHandle_t h,int rows,int cols,int k,int depth,
                    double alpha,const double* x,const double* y,double beta,double* out,
                    unsigned char* w,unsigned char* ca,unsigned char* cb,bool skip_a,bool skip_b,
                    unsigned parts,size_t capacity) {
  const Layout l(rows,cols,k);
  if ((parts!=1 && !(parts==2 && k==65536 && rows<=65535 && cols<=65535)) ||
      !l.valid(capacity,parts)) return false;
  auto a=reinterpret_cast<int8_t*>(ca ? ca : w);
  auto b=reinterpret_cast<int8_t*>(cb ? cb : w+l.bytes_a);
  auto c=reinterpret_cast<int32_t*>(w+l.bytes_a+l.bytes_b);
  auto sa=reinterpret_cast<int16_t*>(a+l.a*mods), sb=reinterpret_cast<int16_t*>(b+l.b*mods);
  if (parts==2) {
    if (!skip_a) split_encode(x,depth,rows,l.ld,a,sa);
    if (!skip_b) split_encode(y,depth,cols,cols,b,sb);
  } else {
    gm::common::matptr_t<int8_t,false> lhs{a},rhs{b};
    if (!skip_a) gm::scaling::fast::scaling<double,i8,mods>(
        nullptr,CUBLAS_OP_T,CUBLAS_SIDE_LEFT,rows,k,x,depth,lhs,l.pitch,l.a,sa);
    if (!skip_b) gm::scaling::fast::scaling<double,i8,mods>(
        nullptr,CUBLAS_OP_N,CUBLAS_SIDE_RIGHT,k,cols,y,depth,rhs,l.pitch,l.b,sb);
  }
  const int one=1,zero=0;
  const int span=l.pitch/parts;
  auto status=cublasGemmStridedBatchedEx(h,CUBLAS_OP_T,CUBLAS_OP_N,l.ld,cols,span,
      &one,a,CUDA_R_8I,span,l.a/parts,b,CUDA_R_8I,span,l.b/parts,&zero,c,CUDA_R_32I,l.ld,l.c,
      mods*parts,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT);
  if (status==CUBLAS_STATUS_INVALID_VALUE || status==CUBLAS_STATUS_NOT_SUPPORTED) return false;
  if (status!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("CUDA CASSCF compact reduction failed");
  const dim3 grid((rows+127)/128,cols);
  if (parts==2) restore<2><<<grid,128>>>(c,sa,sb,out,rows,cols,l.ld,alpha,beta);
  else restore<1><<<grid,128>>>(c,sa,sb,out,rows,cols,l.ld,alpha,beta);
  return true;
}
#ifdef BAGEL_CAS_LOAD_MMA
#include "reduce_streamed.cuh"
#endif
} // namespace reduction
} // namespace bagel::gpu::oz2
#endif
