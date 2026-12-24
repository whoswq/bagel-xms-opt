// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <climits>
#include <cmath>
#include <src/util/cuda/device_rates.h>

namespace bagel { namespace gpu { namespace a1 { namespace schur {

// The two (closed,virtual) vectors survive the whole pass. The other
// workspace holds either one square product or two reciprocal panels.
inline int panel_width(const Data& d) {
  const size_t cv = size_t(d.nc)*d.nv, cc = size_t(d.nc)*d.nc;
  const size_t room = d.available > 2*cv ? d.available-2*cv : 0;
  if (cv <= std::min<size_t>(room,INT_MAX)/cv) return d.nv;
  const size_t pairs = std::min<size_t>(room/2,INT_MAX)/cc;
  const int width = std::max(1,int(std::sqrt(double(pairs))));
  const int panels = 1+(d.nv-1)/width;
  return 1+(d.nv-1)/panels;
}

inline size_t workspace(const Data& d) {
  const size_t width = panel_width(d), rows = d.nc*width;
  return 2*size_t(d.nc)*d.nv + (width==size_t(d.nv) ? 1 : 2)*rows*rows;
}

struct Panel {
  int start, width;
};

// The fast path is a single GEMM. For narrower panels the last index
// (or index pair) becomes the batch dimension, with no packing of dx or yr.
inline void product(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                    int m, int n, int k, double alpha, const double* x, int ldx, int sx,
                    const double* y, int ldy, int sy, double beta, double* z, int ldz, int sz,
                    int count) {
  if (count==1)
    check(cublasDgemm(h,ta,tb,m,n,k,&alpha,x,ldx,y,ldy,&beta,z,ldz));
  else
    check(cublasDgemmStridedBatched(h,ta,tb,m,n,k,&alpha,x,ldx,sx,y,ldy,sy,&beta,z,ldz,sz,count));
}

// For fixed (a,j), the two terms of H(i,a,j,b) are skinny products
// over the same (i,b) tile. Stage both in shared memory and add the two
// FP64 sums before the only global store. The two retained ranks need
// not agree. No padding is read from either compact input.
inline bool fuse_forward(const Data& d, const DeviceRates& rates) {
  return d.nc>=16 && d.nc<=64 && d.nv>=32 && d.rx<=16 && d.rh<=16 &&
      rates.gb_s>0 && rates.fp64_gflops>0 && rates.fp64_gflops<2.*rates.gb_s;
}

static __global__ void joint_forward(int c,int v,int r,int s,Panel a,Panel b,
                                     const double* left,const double* right,
                                     const double* arbi,const double* airj,double* H) {
  const int u=blockIdx.x%a.width, j=blockIdx.x/a.width;
  const int i0=32*blockIdx.y, b0=32*blockIdx.z, va=a.start+u;
  const int lane=threadIdx.x%32, warp=threadIdx.x/32;
  __shared__ double mc[16][32], mv[16][32], x[16][33], y[16][33];
  for (int t=warp;t<r;t+=4)
    mc[t][lane]=i0+lane<c ? left[i0+lane+c*t] : 0.;
  for (int t=warp;t<s;t+=4)
    mv[t][lane]=b0+lane<b.width ? right[b.start+b0+lane+v*t] : 0.;
  const int row=threadIdx.x%16, group=threadIdx.x/16;
  for (int col=group;col<32;col+=8) {
    if (row<r)
      x[row][col]=b0+col<b.width ? arbi[row+r*(va+v*(j+c*(b.start+b0+col)))] : 0.;
    if (row<s)
      y[row][col]=i0+col<c ? airj[row+s*(i0+col+c*(va+v*j))] : 0.;
  }
  __syncthreads();
  double p[2][4]={}, q[2][4]={};
  for (int t=0;t<r;++t) {
    #pragma unroll
    for (int i=0;i<2;++i)
      #pragma unroll
      for (int k=0;k<4;++k) p[i][k]+=mc[t][row+16*i]*x[t][group+8*k];
  }
  for (int t=0;t<s;++t) {
    #pragma unroll
    for (int i=0;i<2;++i)
      #pragma unroll
      for (int k=0;k<4;++k) q[i][k]+=y[t][row+16*i]*mv[t][group+8*k];
  }
  #pragma unroll
  for (int i=0;i<2;++i)
    #pragma unroll
    for (int k=0;k<4;++k) {
      const int z=i0+row+16*i, t=b0+group+8*k;
      if (z<c && t<b.width) H[z+c*(u+a.width*(j+c*t))]=q[i][k]-p[i][k];
    }
}

// H(i,a,j,b) omits the F_ca outer product until the exchange kernel.
inline void forward(cublasHandle_t h, const Data& d, const Vectors& x, Panel a, Panel b, double* H) {
  const int c=d.nc, v=d.nv, r=d.rx, s=d.rh, ca=c*a.width;
  if (d.joint && b.width>=16) {
    joint_forward<<<dim3(ca,(c+31)/32,(b.width+31)/32),128>>>(
        c,v,r,s,a,b,d.M_cx_arbi,d.M_xa_airj,x.arbi,x.airj,H);
    check(cudaGetLastError());
    return;
  }
  const bool full=a.width==v;
  const auto N=CUBLAS_OP_N, T=CUBLAS_OP_T;
  product(h,N,N,c,full ? ca*b.width : a.width,r,-1.,d.M_cx_arbi,c,0,
          x.arbi+r*(a.start+v*c*b.start),r,r*v,0.,H,c,ca,full ? 1 : c*b.width);
  product(h,T,T,full ? ca*c : ca,b.width,s,1.,x.airj+s*c*a.start,s,s*c*v,
          d.M_xa_airj+b.start,v,0,1.,H,ca*c,ca,full ? 1 : c);
}

// Each warp owns four or fewer retained rows. Load columns of H
// contiguously, then read across columns using the padded stride.
template<int Rows>
__global__ void project_arbi(int c,int v,int r,Panel a,Panel b,
                             const double* left,const double* h,double* arbi) {
  __shared__ double column[32][65];
  const int lane=threadIdx.x%32, warp=threadIdx.x/32;
  const int start=32*blockIdx.x, count=a.width*c*b.width;
  #pragma unroll
  for (int j=warp;j<32;j+=4) {
    if (start+j<count) {
      if (lane<c) column[j][lane]=h[lane+c*(start+j)];
      if (lane+32<c) column[j][lane+32]=h[lane+32+c*(start+j)];
    }
  }
  __syncthreads();
  const int col=start+lane;
  if (col>=count) return;
  double sum[Rows]={};
  #pragma unroll 4
  for (int i=0;i<c;++i) {
    const double x=column[lane][i];
    #pragma unroll
    for (int k=0;k<Rows;++k)
      sum[k]+=x*left[i+c*min(warp+4*k,r-1)];
  }
  const int pos=a.start+col%a.width+v*(col/a.width+c*b.start);
  #pragma unroll
  for (int k=0;k<Rows;++k)
    if (warp+4*k<r) arbi[warp+4*k+r*pos]=-sum[k];
}

// One thread follows an (i,a,j) row through all b in this panel.
// Adjacent threads read contiguous H. Accumulate the retained rows
// separately and add each complete panel to AIRJ in the original order.
template<int Rank>
__global__ void project_airj(int c,int v,int s,Panel a,Panel b,
                            const double* left,const double* H,double* airj) {
  const int rows=c*a.width*c, k=128*blockIdx.x+threadIdx.x;
  if (k>=rows) return;
  double sum[Rank]={};
  #pragma unroll 2
  for (int t=0;t<b.width;++t) {
    const double y=H[k+rows*t];
    #pragma unroll
    for (int i=0;i<Rank;++i) sum[i]+=left[t+b.start+v*min(i,s-1)]*y;
  }
  const int col=k%(c*a.width)+c*(a.start+v*(k/(c*a.width)));
  #pragma unroll
  for (int i=0;i<Rank;++i)
    if (i<s) airj[i+s*col]=b.start ? airj[i+s*col]+sum[i] : sum[i];
}

inline void adjoint(cublasHandle_t h, const Data& d, Vectors& y, Panel a, Panel b,
                    const double* H, double* sum) {
  const int c=d.nc, v=d.nv, r=d.rx, s=d.rh, ca=c*a.width;
  const bool full=a.width==v;
  const auto N=CUBLAS_OP_N, T=CUBLAS_OP_T;
  // Schur is the first contributor to these two sectors. ARBI has a
  // distinct output for every (a,b). AIRJ sums over b, starting at zero
  // even for a>0 because apply() visits the reciprocal panel (a,0) first.
  if (d.joint && b.width>=16) {
    const int blocks=1+(ca*b.width-1)/32;
    if (r<=8) project_arbi<2><<<blocks,128>>>(c,v,r,a,b,d.M_cx_arbi,H,y.arbi);
    else if (r<=12) project_arbi<3><<<blocks,128>>>(c,v,r,a,b,d.M_cx_arbi,H,y.arbi);
    else project_arbi<4><<<blocks,128>>>(c,v,r,a,b,d.M_cx_arbi,H,y.arbi);
    check(cudaGetLastError());
  } else {
    product(h,T,N,r,full ? ca*b.width : a.width,c,-1.,d.M_cx_arbi,c,0,H,c,ca,
            0.,y.arbi+r*(a.start+v*c*b.start),r,r*v,full ? 1 : c*b.width);
  }
  if (d.joint && b.width>=16) {
    const int blocks=1+(ca*c-1)/128;
    if (s<=8) project_airj<8><<<blocks,128>>>(c,v,s,a,b,d.M_xa_airj,H,y.airj);
    else if (s<=12) project_airj<12><<<blocks,128>>>(c,v,s,a,b,d.M_xa_airj,H,y.airj);
    else project_airj<16><<<blocks,128>>>(c,v,s,a,b,d.M_xa_airj,H,y.airj);
    check(cudaGetLastError());
  } else {
    product(h,T,T,s,full ? ca*c : ca,b.width,1.,d.M_xa_airj+b.start,v,0,H,ca*c,ca,
            b.start ? 1. : 0.,y.airj+s*c*a.start,s,s*c*v,full ? 1 : c);
  }
  const double one=1.;
  check(cublasDgemv(h,N,ca,c*b.width,&one,H,ca,d.F_ca+c*b.start,1,&one,sum+c*a.start,1));
}

// One thread owns an orbit under (i,a)<->(j,b) and a<->b. Load and
// store the exchanged closed indices through shared memory so both
// directions use contiguous i rows. No other block touches this orbit.
template<int Tile>
__global__ void eliminate(int c, Panel A, Panel B, const double* ec, const double* ev,
                          double e0loc, double shift2, const double* f, const double* m,
                          double* ab, double* ba) {
  const int a=blockIdx.x%A.width, b=blockIdx.x/A.width;
  const int va=A.start+a, vb=B.start+b;
  if (va>vb || blockIdx.y>blockIdx.z) return;
  const int x=threadIdx.x, y=threadIdx.y;
  const int i0=blockIdx.y*Tile, j0=blockIdx.z*Tile;
  const int i=i0+x, j=j0+y, p=j0+x, q=i0+y;
  ab += c*(a+A.width*c*b);
  ba += c*(b+B.width*c*a);
  const int sa=c*A.width, sb=c*B.width;
  __shared__ double reverse[Tile][Tile+1], swapped[Tile][Tile+1];
  if (p<c && q<p) {
    reverse[y][x]=ba[p+sb*q];
    swapped[y][x]=ab[p+sa*q];
  }
  __syncthreads();
  if (i<=j && j<c) {
    const int ia=i+c*va, ib=i+c*vb, ja=j+c*va, jb=j+c*vb;
    const double u=ab[i+sa*j], z=ba[i+sb*j];
    const double v=i==j ? z : reverse[x][y], w=i==j ? u : swapped[x][y];
    const double direct=(u+f[ia]*m[jb])+(v+f[jb]*m[ia]);
    const double exchange=(z+f[ib]*m[ja])+(w+f[ja]*m[ib]);
    const double d=ev[vb]-ec[j]+ev[va]-ec[i];
    const double e=ev[vb]-ec[i]+ev[va]-ec[j];
    const double t=-(d/(d*(d+e0loc)+shift2))*direct;
    const double s=-(e/(e*(e+e0loc)+shift2))*exchange;
    // Fold the forward 1/4 and adjoint 1/2 into (8 I - 4 P_v).
    // For a=b the virtual exchange is the identity on each row.
    const double left=va==vb ? .5*t : t-.5*s;
    const double right=va==vb ? .5*s : s-.5*t;
    ab[i+sa*j]=left;
    if (va!=vb) ba[i+sb*j]=right;
    reverse[x][y]=va==vb ? right : left;
    swapped[x][y]=right;
  }
  __syncthreads();
  if (p<c && q<p) {
    ba[p+sb*q]=reverse[y][x];
    if (va!=vb) ab[p+sa*q]=swapped[y][x];
  }
}

template<int Tile>
inline void mix(const Data& d, Panel a, Panel b, const double* m, double* ab, double* ba) {
  const int blocks=1+(d.nc-1)/Tile;
  eliminate<Tile><<<dim3(a.width*b.width,blocks,blocks),dim3(Tile,Tile)>>>(
      d.nc,a,b,d.eig_c,d.eig_v,d.e0loc,d.shift2,d.F_ca,m,ab,ba);
  check(cudaGetLastError());
}

inline void apply(cublasHandle_t h, const Data& d, const Vectors& x, Vectors& y, double* scratch) {
  const int cv=d.nc*d.nv, width=panel_width(d);
  double *m=scratch, *sum=m+cv, *ab=sum+cv;
  const double one=1., zero=0.;
  check(cublasDgemv(h,CUBLAS_OP_T,d.rxh,cv,&one,x.airs,d.rxh,d.v_airs_aibj,1,&zero,m,1));
  check(cudaMemsetAsync(sum,0,cv*sizeof(double)));
  for (int i=0;i<d.nv;i+=width) {
    const Panel a{i,std::min(width,d.nv-i)};
    for (int j=i;j<d.nv;j+=width) {
      const Panel b{j,std::min(width,d.nv-j)};
      double* ba=i==j ? ab : ab+size_t(d.nc)*d.nc*a.width*b.width;
      forward(h,d,x,a,b,ab);
      if (i!=j) forward(h,d,x,b,a,ba);
      if (d.nc<=8) mix<8>(d,a,b,m,ab,ba);
      else mix<16>(d,a,b,m,ab,ba);
      adjoint(h,d,y,a,b,ab,sum);
      if (i!=j) adjoint(h,d,y,b,a,ba,sum);
    }
  }
  check(cublasDger(h,d.rxh,cv,&one,d.v_airs_aibj,1,sum,1,y.airs,d.rxh));
}

} } } }
