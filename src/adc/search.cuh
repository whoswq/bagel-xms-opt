// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/cuda/runtime.cuh>
#include <src/adc/action.h>
#include <src/adc/fold.cuh>

namespace bagel { namespace adc {
namespace search {

// FP32 is confined to constructing search directions. The diagonal,
// resolvent, subspace algebra, and acceptance tests stay in FP64.
template<bool scatter>
static __global__ void convert(int rows,int cols,int ld,double* dst,const double* src,
                               float* buf,double beta) {
  const unsigned count=unsigned(rows)*cols;
  for (unsigned p=blockIdx.x*blockDim.x+threadIdx.x;p<count;p+=blockDim.x*gridDim.x) {
    const size_t offset=ld==cols ? p : size_t(p/cols)*ld+p%cols;
    if (scatter) dst[offset]=double(buf[p])+(beta ? beta*dst[offset]:0.);
    else buf[p]=float(src[offset]);
  }
}

// Each FP64 read of T feeds both directions for one or two trials.
// For T^T a warp handles 32 adjacent outputs of an occupied panel.
template<bool trans,int trials>
__global__ void apply_t(int rows,int cols,int x,const double* matrix,
                         const double* a,const double* b,double* c,double* d,bool add) {
  __shared__ double part[2*trials][8][trans ? 32:1];
  const int t=threadIdx.x,lane=t%32,warp=t/32;
  const int i=trans ? blockIdx.x*32+lane:blockIdx.x;
  double r[2*trials]={};
  if (i<rows) {
    for (int j=trans ? warp:t;j<cols;j+=trans ? 8:256) {
      const double z=matrix[trans ? j*rows+i:i*cols+j];
      r[0]+=z*a[j];
      r[trials]+=z*b[j];
      if constexpr (trials==2) {
        r[1]+=z*a[x+j];
        r[3]+=z*b[x+j];
      }
    }
  }
  #pragma unroll
  for (int k=0;k<2*trials;++k) {
    if (!trans)
      for (int shift=16;shift;shift/=2) r[k]+=__shfl_down_sync(0xffffffff,r[k],shift);
    if (trans || !lane) part[k][warp][trans ? lane:0]=r[k];
  }
  __syncthreads();
  if (i<rows && warp==0) {
    #pragma unroll
    for (int k=0;k<2*trials;++k) {
      double sum=0;
      if (trans) {
        #pragma unroll
        for (int j=0;j<8;++j) sum+=part[k][j][lane];
      } else {
        sum=lane<8 ? part[k][lane][0]:0.;
        for (int shift=4;shift;shift/=2) sum+=__shfl_down_sync(0xffffffff,sum,shift);
        if (lane) continue;
      }
      double* dst=(k<trials ? c:d)+(k%trials)*x+i;
      *dst=add ? *dst+sum:sum;
    }
  }
}

struct Products {
  gpu::Buffer<float> buf,cache;
  const double* vv=nullptr;
  size_t calls=0,folds=0,reused=0,hits=0;
  bool active=false,encoded=false;
  static int grid(size_t n) { return std::min<size_t>(65535,(n+255)/256); }
  void pack(int rows,int cols,int ld,const double* src,float* dst) {
    convert<false><<<grid(rows*cols),256>>>(rows,cols,ld,nullptr,src,dst,0.);
    gpu::check(cudaGetLastError());
  }

  // U and P are both transient. During the search one FP64 panel holds
  // both FP32 matrices, leaving the other panel for the immutable B_ov.
  // Exact actions overwrite these buffers and invalidate the encoding.
  bool direct(cublasHandle_t handle,int o,int v,int q,int tile,const double* d,
              const double* ov,double* w,double* u,double* p,double* h,
              double omega,double* partial) {
    using gpu::check;
    const int x=o*v,width=tile*v;
    if (!active || !compressible(x,v,q,width)) {
      encoded=false;
      return false;
    }
    ++folds;
    // In the two-column layout W is overwritten by its own image.
    // Keep its packed copy in GEMM scratch and use the head of P for
    // short strips of the back-projection. B_ov stays at the tail.
    const bool inplace=w==h;
    const size_t spare=size_t(x)*(2*width-q);
    auto b=reinterpret_cast<float*>(p)+spare;
    auto f=inplace ? buf.p:reinterpret_cast<float*>(w);
    auto tmp=inplace ? reinterpret_cast<float*>(p):f+size_t(x)*q;
    const int strip=inplace ? std::min<size_t>(x,spare/q):x;
    if (inplace && (!strip || size_t(x)*q>buf.count)) throw std::logic_error("ADC pair scratch");
    auto raw=reinterpret_cast<float*>(u);
    auto response=raw+size_t(width)*x;
    if (!encoded) pack(x,q,q,ov,b);
    else ++reused;
    encoded=true;
    pack(x,q,q,w,inplace ? f:raw);
    if (!inplace) check(cudaMemcpyAsync(f,raw,size_t(x)*q*sizeof(float),cudaMemcpyDeviceToDevice));
    constexpr auto N=CUBLAS_OP_N,T=CUBLAS_OP_T;
    const float one=1.f,zero=0.f;
    // All contiguous leading dimensions are shared between tiles. Only
    // the back-projection is long enough to require FP64 accumulation.
    auto back=[&](int rows,int cols,int ld,bool trans,int base,int rhs,bool add) {
      for (int k=0;k<cols;k+=8192) {
        const int nk=std::min(cols-k,8192);
        for (int i=0;i<rows;i+=strip) {
          const int r=std::min(strip,rows-i);
          check(cublasSgemm(handle,N,trans?T:N,q,r,nk,&one,b+(rhs+k)*q,q,
                            response+(trans?k*ld+i:i*ld+k),ld,&zero,tmp,q));
          ++calls;
          convert<true><<<grid(r*q),256>>>(r,q,q,h+(base+i)*q,nullptr,tmp,(add || k)?1.:0.);
          check(cudaGetLastError());
        }
      }
    };
    for (int first=0;first<x;first+=width) {
      const int nr=std::min(width,x-first),nc=first+nr;
      check(cublasSgemm(handle,T,N,nc,nr,q,&one,b,q,f+first*q,q,&zero,raw,nc));
      ++calls;
      if (width!=x) {
        check(cublasSgemm(handle,T,N,nc,nr,q,&one,f,q,b+first*q,q,&one,raw,nc));
        ++calls;
      }
      pairs::launch(v,nr,nc,first,d,raw,response,omega,width==x,partial);
      back(nr,nc,nc,false,first,0,false);
      if (first) back(first,nr,nc,true,0,first,true);
    }
    return true;
  }

  // Stack two W matrices vertically. Three x*x FP32 slots are enough
  // for both U and both P: once U0 has been read, P1 can take its place.
  // The two FP64 panels U and P must be contiguous.
  void pair(cublasHandle_t handle,int o,int v,int q,const double* d,const double* ov,
            double* w,double* u,double omega0,double omega1,double* partial) {
    using gpu::check;
    const int x=o*v;
    const size_t xx=size_t(x)*x;
    auto response=reinterpret_cast<float*>(u);
    auto raw=response+xx;
    auto tmp=raw+2*xx;
    auto b=tmp+xx-size_t(x)*q;
    if (!encoded) pack(x,q,q,ov,b);
    reused+=1+int(encoded);
    encoded=true;
    folds+=2;
    const float one=1.f,zero=0.f;
    pack(2*x,q,q,w,tmp);
    check(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,x,2*x,q,&one,b,q,tmp,q,&zero,raw,x));
    ++calls;
    pairs::launch(v,x,x,0,d,raw,response,omega0,true,partial);
    pairs::launch(v,x,x,0,d,raw+xx,response+xx,omega1,true,partial+pairs::blocks);
    for (int k=0;k<x;k+=8192) {
      const int nk=std::min(x-k,8192);
      check(cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,q,2*x,nk,&one,b+k*q,q,
                        response+k,x,&zero,tmp,q));
      ++calls;
      convert<true><<<grid(2*x*q),256>>>(2*x,q,q,w,nullptr,tmp,k ? 1.:0.);
      check(cudaGetLastError());
    }
  }

  bool run(cublasHandle_t h,char ta,char tb,int m,int n,int k,double alpha,
           const double* a,int lda,const double* b,int ldb,double beta,double* c) {
    if (!active || !buf.count || std::min({m,n,k})<16 || double(m)*n*k<2.e8) return false;
    // Independent tiles bound both the single-precision scratch and
    // the reduction length. Each partial result is added in FP64.
    // vv is immutable and has exactly the lifetime of this solve. Its
    // contiguous and transposed uses share the same encoded rows.
    const bool cached=b==vv;
    int row=m,col=n,depth=std::min(k,8192);
    while (size_t(row)*col+(size_t(row)+(cached?0:col))*depth>buf.count) {
      int& side=row>=col && row>=depth ? row : col>=depth ? col:depth;
      side=(side+1)/2;
    }
    const bool at=ta=='T',bt=tb=='T';
    const auto A=at ? CUBLAS_OP_T:CUBLAS_OP_N;
    const auto B=bt ? CUBLAS_OP_T:CUBLAS_OP_N;
    float* left=buf.p;
    float* right=left+row*depth;
    float* out=right+(cached ? 0:col*depth);
    const float scale=alpha,zero=0;
    for (int l=0;l<k;l+=depth) {
      const int nk=std::min(depth,k-l);
      for (int i=0;i<m;i+=row) {
        const int nr=std::min(row,m-i);
        pack(at?nk:nr,at?nr:nk,lda,a+(at ? size_t(l)*lda+i:size_t(i)*lda+l),left);
        for (int j=0;j<n;j+=col) {
          const int nc=std::min(col,n-j);
          const size_t offset=bt ? size_t(j)*ldb+l:size_t(l)*ldb+j;
          if (cached) ++hits;
          else pack(bt?nc:nk,bt?nk:nc,ldb,b+offset,right);
          gpu::check(cublasSgemm(h,B,A,nc,nr,nk,&scale,cached?cache.p+offset:right,
                                 cached?ldb:(bt?nk:nc),left,at?nr:nk,&zero,out,nc));
          ++calls;
          convert<true><<<grid(nr*nc),256>>>(nr,nc,n,c+size_t(i)*n+j,nullptr,out,l ? 1.:beta);
          gpu::check(cudaGetLastError());
        }
      }
    }
    return true;
  }
};
} } }
