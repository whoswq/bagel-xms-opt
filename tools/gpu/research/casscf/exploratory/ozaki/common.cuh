// SPDX-License-Identifier: GPL-3.0-or-later
// TPE fixed-operand experiment. No production solver parameters are changed.
#include <src/util/cuda/runtime.cuh>
#include <gemmul8.hpp>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>

using namespace bagel::gpu;
constexpr int ao=778, aux=2876, closed=83, occ=93;
constexpr int modes[]={0,12,13,14,15,16,18,20};
constexpr int repeats=3;
using Host=vector<double>;

Host read(const std::string& path,size_t len) {
  Host x(len);
  std::ifstream file(path,std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(x.data()),len*8) || file.peek()!=EOF)
    throw runtime_error("Unexpected input size "+path);
  return x;
}

// Every product and addition contributes its own error-free residual.
// Only the accumulated correction and the final output are rounded.
template<bool trans=false>
__global__ void compensated(int m,int n,int k,const double* a,int ld,
                             const double* b,double* out,int ldb=0) {
  __shared__ double x[32][trans ? 33 : 32],y[8][32];
  const int i=threadIdx.x,j=threadIdx.y;
  const int row=32*blockIdx.x+i,col=8*blockIdx.y+j;
  double hi=0.,lo=0.;
  for(int first=0;first<k;first+=32) {
    for(int t=j;t<32;t+=8) {
      if constexpr(trans) {
        const int r=32*blockIdx.x+t;
        x[i][t]=r<m && first+i<k ? a[size_t(r)*ld+first+i] : 0.;
      } else x[t][i]=row<m && first+t<k ? a[size_t(first+t)*ld+row] : 0.;
    }
    y[j][i]=col<n && first+i<k ? b[size_t(col)*(ldb ? ldb : k)+first+i] : 0.;
    __syncthreads();
    #pragma unroll 4
    for(int t=0;t<32;++t) {
      const double u=x[t][i],v=y[j][t],p=__dmul_rn(u,v);
      const double sum=__dadd_rn(hi,p),z=__dsub_rn(sum,hi);
      const double round=__dadd_rn(__dsub_rn(hi,__dsub_rn(sum,z)),__dsub_rn(p,z));
      lo+=round+__fma_rn(u,v,-p);
      hi=sum;
    }
    __syncthreads();
  }
  if(row<m && col<n) out[size_t(col)*m+row]=hi+lo;
}
