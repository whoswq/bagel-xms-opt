// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <climits>
#include <cmath>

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

// H(i,a,j,b) omits the F_ca outer product until the exchange kernel.
inline void forward(cublasHandle_t h, const Data& d, const Vectors& x, Panel a, Panel b, double* H) {
  const int c=d.nc, v=d.nv, r=d.rx, s=d.rh, ca=c*a.width;
  const bool full=a.width==v;
  const auto N=CUBLAS_OP_N, T=CUBLAS_OP_T;
  product(h,N,N,c,full ? ca*b.width : a.width,r,-1.,d.M_cx_arbi,c,0,
          x.arbi+r*(a.start+v*c*b.start),r,r*v,0.,H,c,ca,full ? 1 : c*b.width);
  product(h,T,T,full ? ca*c : ca,b.width,s,1.,x.airj+s*c*a.start,s,s*c*v,
          d.M_xa_airj+b.start,v,0,1.,H,ca*c,ca,full ? 1 : c);
}

inline void adjoint(cublasHandle_t h, const Data& d, Vectors& y, Panel a, Panel b,
                    const double* H, double* sum) {
  const int c=d.nc, v=d.nv, r=d.rx, s=d.rh, ca=c*a.width;
  const bool full=a.width==v;
  const auto N=CUBLAS_OP_N, T=CUBLAS_OP_T;
  product(h,T,N,r,full ? ca*b.width : a.width,c,-1.,d.M_cx_arbi,c,0,H,c,ca,
          1.,y.arbi+r*(a.start+v*c*b.start),r,r*v,full ? 1 : c*b.width);
  product(h,T,T,s,full ? ca*c : ca,b.width,1.,d.M_xa_airj+b.start,v,0,H,ca*c,ca,
          1.,y.airj+s*c*a.start,s,s*c*v,full ? 1 : c);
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
