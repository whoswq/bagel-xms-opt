// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/df/cuda/cas_lease.h>
#include <src/util/cuda/runtime.cuh>

namespace bagel { namespace adc {
namespace transform_detail {

// Raw RHF triangles are packed by AO pair with contiguous auxiliary rows.
static __global__ void expand_panel(const double* raw, int start, int nao, int q, double* dst) {
  const int mu=start+blockIdx.x/nao, nu=blockIdx.x%nao;
  const size_t hi=mu>nu ? mu : nu, lo=mu>nu ? nu : mu;
  const size_t pair=hi*(hi+1)/2+lo;
  for (int k=threadIdx.x; k<q; k+=blockDim.x)
    dst[size_t(blockIdx.x)*q+k]=raw[pair*q+k];
}

// A packed row strip starts at (first,first) and extends to the last
// column. The leading dimension of the expanded square is n orbitals.
static __global__ void mirror_strip(const double* src, double* dst, int n, int q,
                                    int rows, int cols) {
  for (int pair=blockIdx.x; pair<rows*cols; pair+=gridDim.x) {
    const int i=pair/cols, j=pair%cols;
    if (j<i) continue;
    for (int k=threadIdx.x; k<q; k+=blockDim.x) {
      const double value=src[size_t(pair)*q+k];
      dst[(size_t(i)*n+j)*q+k]=value;
      if (i!=j) dst[(size_t(j)*n+i)*q+k]=value;
    }
  }
}
} // namespace transform_detail

// Input AO[mu,nu,Q] and output MO[p,r,Q] have contiguous Q. The caller
// owns the three output buffers and any RHF lease, and excludes both from
// budget_bytes. The lease may be released immediately after the return.
inline bool transform_gpu(cublasHandle_t h, size_t budget_bytes, int nao, int o, int v, int q,
                          const double* ao, const double* metric, const double* coeff,
                          double* oo, double* ov, double* vv, const gpu::CasDFLease* lease=nullptr) {
  using gpu::check;
  if (sizeof(size_t)<8 || nao<1 || o<1 || v<1 || q<1 || o>nao-v || nao>46340 ||
      nao>std::numeric_limits<int>::max()/q)
    throw std::length_error("ADC(2) unsupported DF transform dimensions");
  int device=-1;
  if (lease) check(cudaGetDevice(&device));
  const bool reuse=lease && lease->owner && !lease->whitened && lease->raw && lease->metric &&
                   lease->n==nao && lease->q==q && lease->device==device;
  const int n=o+v, ld_ao=nao*q, ld_mo=n*q;
  const size_t words=budget_bytes/sizeof(double);
  const size_t fixed=reuse ? size_t(nao)*n : std::max(size_t(nao)*n,size_t(q)*q);
  const size_t row=size_t(ld_ao)+ld_mo;
  if (words<fixed+row) return false;
  // Distribute the rows evenly, avoiding a final narrow accumulation.
  const int limit=std::min<size_t>(nao,(words-fixed)/row);
  const int blocks=(nao+limit-1)/limit, panel=(nao+blocks-1)/blocks;
  gpu::Buffer<> params(fixed), scratch(row*panel);
  cudaStream_t stream;
  check(cublasGetStream(h,&stream));
  auto upload=[&](double* dst,const double* src,size_t count) {
    check(cudaMemcpyAsync(dst,src,count*sizeof(double),cudaMemcpyHostToDevice,stream));
    gpu::device_traffic().h2d+=count*sizeof(double);
  };
  const double one=1.,zero=0.;
  // Store the upper part of each square temporarily in compact strips.
  // The reverse traversal lets us expand a strip in place after whitening
  // without touching rows that have yet to be read.
  auto strips=[&](auto apply) {
    auto visit=[&](int p,int r,int rows,int cols,double* out,bool square) {
      const int width=square ? std::min(panel,64) : panel;
      for (int end=rows; end>0; ) {
        const int first=std::max(0,end-width), skip=square ? first : 0;
        apply(p+first,r+skip,end-first,cols-skip,out+size_t(first)*cols*q,square ? cols : 0);
        end=first;
      }
    };
    visit(0,0,o,o,oo,true);
    visit(0,o,o,v,ov,false);
    visit(o,o,v,v,vv,true);
  };
  upload(params.p,coeff,size_t(nao)*n);
  double* half=scratch.p+size_t(panel)*ld_ao;
  for (int start=0; start<nao; start+=panel) {
    const int take=std::min(panel,nao-start);
    if (reuse) {
      transform_detail::expand_panel<<<take*nao,256,0,stream>>>(lease->raw,start,nao,q,scratch.p);
      check(cudaGetLastError());
    } else {
      upload(scratch.p,ao+size_t(start)*ld_ao,size_t(take)*ld_ao);
    }
    // H[mu,r,Q] = sum_nu AO[mu,nu,Q] C[nu,r]. Stream each AO only once.
    check(cublasDgemmStridedBatched(h,CUBLAS_OP_N,CUBLAS_OP_N,q,n,nao,&one,
        scratch.p,q,ld_ao,params.p,nao,0,&zero,half,q,ld_mo,take));
    strips([&](int p,int r,int rows,int cols,double* out,int) {
      check(cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,q*cols,rows,take,&one,
          half+size_t(r)*q,ld_mo,params.p+size_t(p)*nao+start,nao,start ? &one : &zero,out,q*cols));
    });
  }
  // Reuse both allocations. Each strip has at most panel*n*q elements.
  if (!reuse) upload(params.p,metric,size_t(q)*q);
  const double* inverse=reuse ? lease->metric : params.p;
  strips([&](int,int,int rows,int cols,double* out,int square) {
    const int pairs=rows*cols;
    check(cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,q,pairs,q,&one,inverse,q,out,q,&zero,scratch.p,q));
    if (square) {
      const int first=square-cols;
      transform_detail::mirror_strip<<<std::min(pairs,65535),256,0,stream>>>(
          scratch.p,out+size_t(first)*q,square,q,rows,cols);
      check(cudaGetLastError());
    } else {
      check(cudaMemcpyAsync(out,scratch.p,sizeof(double)*pairs*q,cudaMemcpyDeviceToDevice,stream));
    }
  });
  check(cudaStreamSynchronize(stream));
  return true;
}

} }
