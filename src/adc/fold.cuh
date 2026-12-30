// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/cuda/runtime.cuh>

namespace bagel { namespace adc { namespace pairs {

// A warp visits 32 consecutive b indices. Stage the two transposed
// permutations through padded shared memory. Exchange, the resolvent and
// norm are evaluated together without materializing S or a denominator.
constexpr int blocks=512;
template<class T,bool full>
__global__ void resolve(int v,int ni,int nj,int first,const double* gap,const T* u,
                        T* p,double omega,double* partial) {
  __shared__ T ex[32][33],tr[32][33];
  __shared__ double sums[256];
  const int x=threadIdx.x,y=threadIdx.y,tid=y*32+x;
  const int width=(v+31)/32,ld=nj*v;
  const int total=ni*nj*width*width;
  double sum=0.;
  for (int t=blockIdx.x;t<total;t+=gridDim.x) {
    const int ia=t/(width*width),i=ia/nj,j=ia%nj;
    const int a0=t/width%width*32,b0=t%width*32;
    // Each retained entry has valid partners at the transposed indices,
    // including partial last tiles. The inputs of a panel already hold S.
    #pragma unroll
    for (int r=y;r<32;r+=8) {
      const int b=b0+r,a=a0+x;
      if (a<v && b<v) {
        ex[r][x]=u[(i*v+b)*ld+j*v+a];
        if (full) tr[r][x]=u[(j*v+b)*ld+i*v+a];
      }
    }
    __syncthreads();
    #pragma unroll
    for (int r=y;r<32;r+=8) {
      const int a=a0+r,b=b0+x;
      if (a<v && b<v) {
        const int k=(i*v+a)*ld+j*v+b;
        const double s=double(u[k])+(full ? double(tr[x][r]):0.);
        const double e=double(ex[x][r])+(full ? double(u[(j*v+a)*ld+i*v+b]):0.);
        const double f=1./(omega-gap[(first+i)*v+a]-gap[j*v+b]);
        const double val=(2*s-e)*f;
        p[k]=T(val);
        sum+=(full || j>=first ? .5:1.)*s*f*val;
      }
    }
    __syncthreads();
  }
  sums[tid]=sum;
  __syncthreads();
  for (int d=128;d;d/=2) {
    if (tid<d) sums[tid]+=sums[tid+d];
    __syncthreads();
  }
  if (!tid) partial[blockIdx.x]=sums[0]+(first ? partial[blockIdx.x]:0.);
}

template<class T>
void launch(int v,int rows,int cols,int start,const double* gap,const T* u,T* p,
            double omega,bool full,double* partial) {
  const dim3 group(32,8);
  if (full)
    resolve<T,true><<<blocks,group>>>(v,rows/v,cols/v,0,gap,u,p,omega,partial);
  else
    resolve<T,false><<<blocks,group>>>(v,rows/v,cols/v,start/v,gap,u,p,omega,partial);
  gpu::check(cudaGetLastError());
}

} } }
