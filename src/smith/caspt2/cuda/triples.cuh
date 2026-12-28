// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <climits>

namespace bagel { namespace gpu { namespace a1 { namespace triples {

constexpr int threads = 256, chunk = 16;
inline int blocks(int n) { return 1+(n-1)/threads; }
inline int chunks(int m) { return 1+(m-1)/chunk; }

// Groups 6 and 7 share the same scratch. Each group retains one virtual
// (ARST) or one closed (RIST) index of length n in the active contractions.
inline size_t workspace(const Data& d) {
  if (!d.nc) {
    const size_t cols=size_t(d.nv)*d.na, cube=cols*d.na*d.na;
    const size_t panel=2*cols*d.rxx;
    if (std::max(2*cube,panel)>INT_MAX)
      throw runtime_error("CASPT2 triples panel exceeds the indexing limit");
    return 3*cube+panel;
  }
  auto group = [&](size_t n, int m, size_t r, size_t s) {
    const size_t cols = n*d.na, cube = cols*d.na*d.na;
    const size_t panel = cols*std::max(2*s,size_t(d.rxh));
    const size_t partial = r*n*n*chunks(m);
    if (std::max({2*cube,panel,partial}) > INT_MAX)
      throw runtime_error("CASPT2 triples panel exceeds the indexing limit");
    return std::max(5*cube+cols+panel, 2*partial+r*n);
  };
  return std::max(group(d.nv,d.nc,d.rx,d.rxx),group(d.nc,d.nv,d.rh,d.rhh));
}

// Contract Y^T on all columns first, then gather the active indices for Z.
// In group 6 the P_airs_tr matrix is exactly (2*Y_xh[1]-Y_xh[0])^T.
// Taking that trace here also lets the reverse contraction use Y_xh alone.
template<bool Arst, bool PairOnly>
__global__ void gather(int count, int a, int n, const double* pair, const double* airs,
                       double* u, double* trace) {
  const int t = blockIdx.x*blockDim.x+threadIdx.x;
  if (t>=count) return;
  const int aa = a*a, i = t%a, j = t/a%a, k = t/aa%a, b = t/(aa*a);
  if (PairOnly) {
    u[t] = pair[i+a*j+aa*(b+n*k)];
    return;
  } else if (Arst) {
    // pair(i,j,b,k), airs(i,j,spin,k,b)
    u[t] = pair[i+a*j+aa*(b+n*k)] - airs[i+a*k+aa+2*aa*(j+a*b)]
                                    - airs[j+a*k+2*aa*(i+a*b)];
  } else {
    // pair(i,j,k,b), airs(i,j,spin,b,k)
    u[t] = airs[i+a*j+2*aa*(b+n*k)] + airs[i+a*k+aa+2*aa*(b+n*j)]
                                     - pair[j+a*k+aa*(i+a*b)];
  }
  if (t<a*n) {
    double sum = 0.;
    for (int l=0; l<a; ++l) {
      const int col = l+a*(t/a);
      if (Arst) {
        const int row = i+a*l+2*aa*col;
        sum += 2.*airs[row+aa]-airs[row];
      } else {
        sum += pair[i+a*l+aa*col]-2.*pair[l+a*i+aa*col];
      }
    }
    trace[t] = sum;
  }
}

// Store both pair permutations side by side for a single Y_xx or Y_hh
// multiplication. Their different column orders allow both trailing F
// contractions to accumulate directly in the full pair vector.
template<bool Arst, bool PairOnly>
__global__ void scatter(int count, int a, int n, const double* q, const double* trace,
                        double* pair, double* airs) {
  const int t = blockIdx.x*blockDim.x+threadIdx.x;
  if (t>=count) return;
  const int aa = a*a, i = t%a, j = t/a%a, k = t/aa%a, b = t/(aa*a);
  const int ij = i+a*j, ji = j+a*i;
  if (Arst) {
    if (!PairOnly) {
      const int row = ij+2*aa*(k+a*b);
      const double tr = j==k ? trace[i+a*b] : 0.;
      airs[row]    = -q[k+a*ij+aa*a*b]-tr;
      airs[row+aa] = -q[i+a*k+aa*(j+a*b)]+2.*tr;
    }
    pair[ij+aa*(b+n*k)] = q[t];
    pair[count+ji+aa*(k+a*b)] = q[t];
  } else {
    const int row = ij+2*aa*(b+n*k);
    airs[row]    = q[t];
    airs[row+aa] = q[i+a*k+aa*(j+a*b)];
    double val = -q[k+a*ij+aa*a*b];
    if (j==k) val += trace[i+a*b];
    if (i==k) val -= 2.*trace[j+a*b];
    pair[ji+aa*(b+n*k)] = val;
    pair[count+t] = val;
  }
}

// 6a/b-iii and 7a/b-iii: read each mixed element (mu,i,l,j) once for
// both F_ca contractions. The adjoint owns the same element in y.
template<bool Arst>
__global__ void mixed(int count, int r, int n, int m, const double* f, const double* x,
                      const double* q, double* y, double* first, double* last) {
  const int t = blockIdx.x*blockDim.x+threadIdx.x;
  if (t>=count) return;
  const int rn = r*n, i = t/r%n, j = t/rn%n, start = t/(rn*n)*chunk;
  const int row = t%rn, other = t%r+r*j;
  const double qi = q[row], qj = q[other];
  double si = 0., sj = 0.;
  for (int l=start; l<m && l-start<chunk; ++l) {
    const int pos = row+rn*(l+m*j);
    const double fi = f[Arst ? l+m*i : i+n*l], fj = f[Arst ? l+m*j : j+n*l];
    const double v = x[pos];
    si += fj*v;
    sj += fi*v;
    y[pos] += Arst ? 2.*fj*qi-fi*qj : 2.*fi*qj-fj*qi;
  }
  first[t] = si;
  last[t+rn*(i-j)+r*(j-i)] = sj;
}

template<bool Arst>
__global__ void reduce_mixed(int rn, size_t count, const double* first, const double* last, double* t) {
  const int row = blockIdx.x*blockDim.x+threadIdx.x;
  if (row>=rn) return;
  double sum = 0.;
  for (size_t p=row; p<count; p+=rn)
    sum += Arst ? 2.*first[p]-last[p] : 2.*last[p]-first[p];
  t[row] = sum;
}

// A contiguous column-major contraction, optionally batched over the
// trailing external index with the same F in every batch.
inline void gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                 int m, int n, int k, double alpha, const double* a, const double* b,
                 double beta, double* c, int batch=1) {
  const int lda = ta==CUBLAS_OP_N ? m : k, ldb = tb==CUBLAS_OP_N ? k : n;
  if (batch==1)
    check(cublasDgemm(h,ta,tb,m,n,k,&alpha,a,lda,b,ldb,&beta,c,m));
  else
    check(cublasDgemmStridedBatched(h,ta,tb,m,n,k,&alpha,a,lda,m*k,b,ldb,0,&beta,c,m,m*n,batch));
}

template<bool Arst, bool PairOnly=false>
inline void group(cublasHandle_t h, const Data& d, const Vectors& x, Vectors& y, double* tmp,
                  ozaki::Route* products, bool include_mixed=true) {
  static_assert(!PairOnly || Arst, "Only ARBS and ARST survive when nc=0");
  const auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
  const double s05 = 0.7071067811865475244;
  const int a = d.na, aa = a*a, n = Arst ? d.nv : d.nc, m = Arst ? d.nc : d.nv;
  const int r = Arst ? d.rx : d.rh, s = Arst ? d.rxx : d.rhh, p = d.rxh;
  const int rank = Arst ? d.rxxh : d.rxhh, cols = a*n, cube = aa*cols;
  const double* Y = Arst ? d.Y_xx : d.Y_hh;
  const double* Z = Arst ? d.Z_xxh : d.Z_xhh;
  const double* W = Arst ? d.W_tr_xxh : d.W_tr_xhh_risj;
  const double* V = Arst ? d.W_arbi_arst : d.W_airj_rist;
  const double* xt = Arst ? x.arst : x.rist;
  double* yt = Arst ? y.arst : y.rist;
  double* u = tmp, *trace = u+cube, *pair = trace+(PairOnly ? 0 : cols);
  double* airs = pair+2*cube, *buf = airs+(PairOnly ? 0 : 2*cube);

  // ARBS/RISJ and AIRS -> ARST/RIST.
  if (Arst)
    gemm(h,N,T,s*n,a,n,2.*s05,x.arbs,d.F_xa,0.,buf);
  else
    gemm(h,N,N,s,a,n,2.*s05,x.risj,d.F_cx,0.,buf,n);
  gemm(h,T,N,aa,cols,s,1.,Y,buf,0.,pair);
  if (!PairOnly) {
    if (Arst)
      gemm(h,N,N,p,a,m,1.,x.airs,d.F_cx,0.,buf,n);
    else
      gemm(h,N,T,p*n,a,m,1.,x.airs,d.F_xa,0.,buf);
    gemm(h,T,N,2*aa,cols,p,1.,d.Y_xh,buf,0.,airs);
  }
  gather<Arst,PairOnly><<<blocks(cube),threads>>>(cube,a,n,pair,airs,u,trace);
  check(cudaGetLastError());
  // These two views of Z have different layouts. Never share the encoding
  // between the forward action and its transpose, even with the same Z.
  if (products) products->gemm(h,N,rank,n,aa*a,Z,u,yt,true);
  else gemm(h,N,N,rank,n,aa*a,1.,Z,u,1.,yt);
  if (!PairOnly) gemm(h,N,N,rank,n,a,1.,W,trace,1.,yt);

  // ARST/RIST -> ARBS/RISJ and AIRS.
  if (products) products->gemm(h,T,aa*a,n,rank,Z,xt,u);
  else gemm(h,T,N,aa*a,n,rank,1.,Z,xt,0.,u);
  if (!PairOnly) gemm(h,T,N,a,n,rank,1.,W,xt,0.,trace);
  scatter<Arst,PairOnly><<<blocks(cube),threads>>>(cube,a,n,u,trace,pair,airs);
  check(cudaGetLastError());
  gemm(h,N,N,s,2*cols,aa,s05,Y,pair,0.,buf);
  const double* f = Arst ? d.F_xa : d.F_cx;
  double* yp = Arst ? y.arbs : y.risj;
  gemm(h,N,Arst ? N : T,s*n,n,a,1.,buf,f,1.,yp);
  gemm(h,N,Arst ? N : T,s,n,a,1.,buf+s*cols,f,1.,yp,n);
  if (PairOnly) return;
  gemm(h,N,N,p,cols,2*aa,1.,d.Y_xh,airs,0.,buf);
  if (Arst)
    gemm(h,N,T,p,m,a,1.,buf,d.F_cx,1.,y.airs,n);
  else
    gemm(h,N,N,p*n,m,a,1.,buf,d.F_xa,1.,y.airs);

  if (!include_mixed) return;  // A joint MS-MR tail has already summed all references.
  // ARBI/AIRJ <-> ARST/RIST. Reuse the projection after both partial sums.
  const int count = r*n*n*chunks(m);
  double* first = tmp+r*n, *last = first+count;
  gemm(h,T,N,r,n,rank,1.,V,xt,0.,tmp);
  mixed<Arst><<<blocks(count),threads>>>(count,r,n,m,d.F_ca,Arst ? x.arbi : x.airj,tmp,
                                         Arst ? y.arbi : y.airj,first,last);
  check(cudaGetLastError());
  reduce_mixed<Arst><<<blocks(r*n),threads>>>(r*n,count,first,last,tmp);
  check(cudaGetLastError());
  gemm(h,N,N,rank,n,r,1.,V,tmp,1.,yt);
}

inline void apply(cublasHandle_t h, const Data& d, const Vectors& x, Vectors& y, double* scratch,
                  ozaki::Route* products) {
  group<true>(h,d,x,y,scratch,products);
  group<false>(h,d,x,y,scratch,products);
}

} } } }
