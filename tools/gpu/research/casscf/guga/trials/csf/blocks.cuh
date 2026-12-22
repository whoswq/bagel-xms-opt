// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "blocks.h"

namespace csf_blocks {
template<bool Compress>
__global__ void project(int n,int inputs,const Row* __restrict__ rows,
                        const uint32_t* __restrict__ perm,const uint32_t* __restrict__ off,
                        const uint32_t* __restrict__ col,const double* __restrict__ val,
                        const double* __restrict__ x,double* y) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  const auto row=rows[i];
  const unsigned p=row.code & ~sign;
  x+=size_t(blockIdx.y)*inputs;
  double sum=0.;
  for (unsigned k=off[p];k<off[p+1];++k) {
    const unsigned src=row.base+col[k];
    const double coeff=(row.code&sign) ? -val[k] : val[k];
    sum+=coeff*x[Compress ? perm[src] : src];
  }
  y[size_t(blockIdx.y)*n+(Compress ? i : perm[i])]=sum;
}

struct Device {
  Buffer<Row> rows;
  Buffer<uint32_t> perm, off, col;
  Buffer<double> val;
  bool upload(int m,int d,CiCsr u,CiCsr t) {
    Host h;
    const auto start=std::chrono::steady_clock::now();
    const size_t original=12*(u.nnz+t.nnz)+8*(size_t(m)+d+2);
    if (!h.build(m,d,u,t)) {
      std::printf("  CSF_MAP compact=0 original_bytes=%zu\n",original);
      return false;
    }
    rows.upload(h.rows);
    perm.upload(h.perm);
    off.upload(h.off);
    col.upload(h.col);
    val.upload(h.val);
    const auto elapsed=std::chrono::steady_clock::now()-start;
    std::printf("  CSF_MAP compact=1 types=%zu original_bytes=%zu packed_bytes=%zu setup_us=%lld\n",
                h.types.size(),original,h.bytes(),
                static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()));
    return true;
  }
  template<bool Compress>
  void apply(int states,int m,int d,const double* x,double* y) const {
    const int n=Compress ? m : d;
    project<Compress><<<dim3((n+127)/128,states),128>>>(n,Compress ? d : m,
        rows.p+(Compress ? 0 : m),perm.p,off.p,col.p,val.p,x,y);
    check(cudaGetLastError());
  }
};
} // namespace csf_blocks
