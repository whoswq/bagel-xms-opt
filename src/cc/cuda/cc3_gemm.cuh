// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/cuda/runtime.cuh>

namespace bagel { namespace cc { namespace cc3 { namespace device_detail {

// The first and last products have a short side v. Large square tiles can
// do almost as much arithmetic in the fringe as in the active rectangle.
// Each thread computes an RM by RN register tile. Stage contiguous rows
// from the two input slabs, including the strided occupied contraction.
// A is transposed for the three TN products. B is always column-major.
template<int RM,int RN,int WX,int WY,int TK,bool transpose,class T,bool cut=false,int lanes=1>
__global__ void narrow_gemm(int m,int n,int k,const T* const* aa,int lda,
             const T* const* bb,int ldb,T* const* cc,int ldc,T alpha,T beta) {
  constexpr int bm=RM*WX,bn=RN*WY,nt=WX*WY;
  static_assert(lanes==1 || (lanes==2 && nt==16));
  const int im=blockIdx.x*bm,jn=blockIdx.y*bn,t=threadIdx.x%nt;
  // Two half-warps can handle two small independent matrices.
  const int group=threadIdx.x/nt;
  const T* a=aa[blockIdx.z*lanes+group]+(transpose ? im*lda : im);
  const T* b=bb[blockIdx.z*lanes+group]+jn*ldb;
  T* c=cc[blockIdx.z*lanes+group]+jn*ldc+im;
  __shared__ T lhs[lanes][TK][bm+1],rhs[lanes][TK][bn+1];
  auto& at=lhs[group];
  auto& bt=rhs[group];
  T s[RN][RM]={};
  const int x=t%WX,y=t/WX;
  for (int base=0;base<k;base+=TK) {
    #pragma unroll
    for (int z=t;z<bm*TK;z+=nt) {
      const int h=transpose?z%TK:z/bm,l=transpose?z/TK:z%bm;
      at[h][l]=base+h<k && im+l<m ? a[transpose?l*lda+base+h:(base+h)*lda+l] : 0.;
    }
    #pragma unroll
    for (int z=t;z<bn*TK;z+=nt) {
      const int h=z%TK,l=z/TK;
      bt[h][l]=base+h<k && jn+l<n ? b[l*ldb+base+h] : 0.;
    }
    if constexpr (nt*lanes==32) __syncwarp(); else __syncthreads();
    #pragma unroll
    for (int h=0;h<TK;++h){
      // A short last panel can contain a large fraction of zero products.
      // All threads leave together, before the same block barrier.
      if constexpr (cut) if (base+h>=k) break;
      #pragma unroll
      for (int j=0;j<RN;++j) {
        const T r=bt[h][y+WY*j];
        #pragma unroll
        for (int i=0;i<RM;++i)
          s[j][i]+=at[h][x+WX*i]*r;
      }
    }
    if constexpr (nt*lanes==32) __syncwarp(); else __syncthreads();
  }
  #pragma unroll
  for(int j=0;j<RN;++j) {
    if(jn+y+j*WY<n) {
      #pragma unroll
      for(int i=0;i<RM;++i) if (im+x+i*WX<m) {
        const int d=(y+j*WY)*ldc+x+i*WX;
        const T r=alpha<T(0) ? -s[j][i] : s[j][i];
        c[d]=beta==T(0) ? r : c[d]+r;
      }
    }
  }
}

template<bool Transpose,class T>
inline void narrow(int m,int n,int k,T alpha,T** a,int lda,T** b,int ldb,T beta,T** c,int count) {
  if ((alpha!=T(1) && alpha!=T(-1)) || (beta!=T(0) && beta!=T(1)))
    throw std::invalid_argument("CC3 signed product coefficients");
  // Select the short edge by padded extent. The three short reductions
  // stop at K, whereas for K=v^2 the full unrolled loop is cheaper.
  const auto pad=[](int x,int w){ return ((x+w-1)/w)*w; };
  const int side=Transpose && n>=m ? m : n;
  const bool small=pad(side,24)<pad(side,32);
  const int coarse=pad(side,small?24:32);
  const int fine=std::min(pad(side,20),pad(side,28));
  auto launch=[&](auto kernel,int bm,int bn,int threads,int lanes=1) {
    kernel<<<dim3((m+bm-1)/bm,(n+bn-1)/bn,count/lanes),threads>>>(m,n,k,a,lda,b,ldb,c,m,alpha,beta);
    gpu::check(cudaGetLastError());
  };
  if constexpr (!Transpose) {
    if (fine<coarse && fine==pad(n,20)) launch(narrow_gemm<2,5,16,4,8,false,T,true>,32,20,64);
    else if (fine<coarse) launch(narrow_gemm<2,7,16,4,8,false,T,true>,32,28,64);
    else if (small) launch(narrow_gemm<4,3,16,8,8,false,T,true>,64,24,128);
    else launch(narrow_gemm<4,4,16,8,8,false,T,true>,64,32,128);
  } else if constexpr (sizeof(T)==4) {
    launch(narrow_gemm<4,2,16,8,16,true,T>,64,16,128);
  } else if (n<m) {
    if (n<=6) launch(narrow_gemm<2,3,32,2,8,true,T,true>,64,6,64);
    else if (n<=8) launch(narrow_gemm<4,1,16,8,8,true,T,true>,64,8,128);
    else if (n<=12) launch(narrow_gemm<4,3,16,4,8,true,T,true>,64,12,64);
    else if (n<=14) launch(narrow_gemm<2,7,32,2,8,true,T,true>,64,14,64);
    else if (n<=16) launch(narrow_gemm<4,2,16,8,8,true,T,true>,64,16,128);
    else if (n<=20) launch(narrow_gemm<4,5,16,4,8,true,T,true>,64,20,64);
    else if (small) launch(narrow_gemm<4,3,16,8,8,true,T,true>,64,24,128);
    else launch(narrow_gemm<4,4,16,8,8,true,T,true>,64,32,128);
  } else if (m==n) {
    // The short dot-product tiles need only half a warp per matrix.
    if (pad(m,40)<coarse) launch(narrow_gemm<5,1,4,8,8,true,T>,20,8,32);
    else if (count%2==0 && pad(m,28)<coarse && pad(m,28)<pad(m,20))
      launch(narrow_gemm<7,7,4,4,8,true,T,false,2>,28,28,32,2);
    else if (count%2==0 && pad(m,20)==fine && fine*pad(m,12)<coarse*coarse)
      launch(narrow_gemm<3,5,4,4,8,true,T,false,2>,12,20,32,2);
    else if (pad(m,20)==fine && fine*pad(m,32)<coarse*coarse) launch(narrow_gemm<5,4,4,8,8,true,T>,20,32,32);
    else if (small) launch(narrow_gemm<3,3,8,8,8,true,T>,24,24,64);
    else launch(narrow_gemm<2,4,16,8,8,true,T>,32,32,128);
  } else {
    if (fine<coarse && fine==pad(m,20)) launch(narrow_gemm<5,2,4,16,8,true,T,true>,20,32,64);
    else if (fine<coarse) launch(narrow_gemm<7,2,4,16,8,true,T,true>,28,32,64);
    else if (small) launch(narrow_gemm<3,3,8,8,8,true,T,true>,24,24,64);
    else launch(narrow_gemm<2,4,16,8,8,true,T,true>,32,32,128);
  }
}

} } } } // namespace bagel::cc::cc3::device_detail
