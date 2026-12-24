// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <climits>
#include <cmath>
#include <src/util/cuda/device_rates.h>

namespace bagel { namespace gpu { namespace a1 { namespace pairs {

// The mixed sector has shape (r,d,q,d): (rx,v,c,v) or (rh,c,v,c).
// Its partner with two like indices has shape (s,d,d).
inline size_t workspace(const Data& d) {
  auto edge = [&](size_t r, size_t s, size_t outer, size_t middle) {
    const size_t panel = r*d.na*outer*outer, pair = s*outer*outer;
    const size_t stacked = 2*r*d.na*outer*middle;
    if (std::max({panel,pair,stacked}) > INT_MAX)
      throw runtime_error("CASPT2 pair panel exceeds the indexing limit");
    return std::max(panel+std::max(panel,pair), 2*stacked);
  };
  return std::max(edge(d.rx,d.rxx,d.nv,d.nc),edge(d.rh,d.rhh,d.nc,d.nv));
}

constexpr int threads = 256;
inline int blocks(int n) { return 1+(n-1)/threads; }

// (mu,u,i,j) <-> (mu,i,u,j). The last index is the batch dimension.
template<bool Pack>
__global__ void pair_panel(int n, int r, int a, int d, const double* src, double* dst) {
  const int k = blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=n) return;
  const int u = k/r%a, i = k/(r*a)%d;
  const int l = k + r*(i+d*u-u-a*i);
  dst[Pack ? l : k] = src[Pack ? k : l];
}

static __global__ void add_exchange(int n, int s, int d, const double* src, double* dst) {
  const int k = blockIdx.x*blockDim.x+threadIdx.x;
  if (k<n) dst[k] += src[k%s+s*(k/(s*d)+d*(k/s%d))];
}

// Groups 2 and 3. Project through the active space before applying F.
// The adjoint contracts F just once for both the direct and exchanged terms.
template<bool VirtualPair>
inline void pair_edge(cublasHandle_t h, int r, int s, int a, int d, int q,
                      const double* f, const double* k, const double* ksw,
                      const double* pair, const double* mixed, double* ypair, double* ymixed,
                      double* tmp) {
  const double zero = 0., one = 1., half = .5;
  const int ra = r*a, rd = r*d, dd = d*d, n = ra*dd;
  const int ldf = VirtualPair ? q : a; // F_cx or F_xa
  const auto forward = VirtualPair ? CUBLAS_OP_T : CUBLAS_OP_N;
  const auto reverse = VirtualPair ? CUBLAS_OP_N : CUBLAS_OP_T;
  double* packed = tmp+n;
  check(cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,ra,dd,s,&one,k,ra,pair,s,&zero,tmp,ra));
  pair_panel<true><<<blocks(n),threads>>>(n,r,a,d,tmp,packed);
  check(cudaGetLastError());
  check(cublasDgemmStridedBatched(h,CUBLAS_OP_N,forward,rd,q,a,&one,packed,rd,rd*a,
                                 f,ldf,0,&one,ymixed,rd,rd*q,d));
  check(cublasDgemmStridedBatched(h,CUBLAS_OP_N,reverse,rd,a,q,&one,mixed,rd,rd*q,
                                 f,ldf,0,&zero,packed,rd,rd*a,d));
  pair_panel<false><<<blocks(n),threads>>>(n,r,a,d,packed,tmp);
  check(cudaGetLastError());
  check(cublasDgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,s,dd,ra,&half,k,ra,tmp,ra,&one,ypair,s));
  check(cublasDgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,s,dd,ra,&half,ksw,ra,tmp,ra,&zero,packed,s));
  add_exchange<<<blocks(s*dd),threads>>>(s*dd,s,d,packed,ypair);
  check(cudaGetLastError());
}

// The same F_xa acts on each of the q*d batches. Combining the exchange
// batches gives the same GEMM dimensions as the direct term, at the cost of
// one round trip through a mixed-sector buffer. Reuse only existing scratch.
inline bool flatten_exchange(const Data& d, size_t scratch, const DeviceRates& rates) {
  if (d.rx>16 || d.na>16 || d.nv<32 || d.nv<2*d.na ||
      !(rates.gb_s>0 && rates.fp64_gflops>0 && rates.launch_us>0)) return false;
  const size_t rows=size_t(d.rx)*d.nc*d.nv;
  if (scratch/rows<size_t(d.nv)+2*d.na) return false;
  const double count=double(rows)*d.nv;
  // Restrict the extra four vector transfers to less than the time for
  // the two unpadded FP64 products at the measured device rates.
  const double transfer=rates.launch_us+4.*sizeof(double)*count/(1.e3*rates.gb_s);
  const double compute=4.*d.na*count/(1.e3*rates.fp64_gflops);
  return std::isfinite(transfer+compute) && transfer<compute;
}

// exchange(mu,j,k,i) holds the forward product. Each thread consumes a
// unique element and puts the transposed input for the adjoint in its place.
static __global__ void exchange_in_place(int rows, int r, int d, const double* mixed,
                                         double* ymixed, double* exchange) {
  const int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=rows*d) return;
  const int pos=k%r+r*(k/(r*d))+rows*(k/r%d);
  ymixed[k]+=exchange[pos];
  exchange[pos]=mixed[k];
}

// K_airs produces (mu,u,A/B,closed,virtual). The direct term couples the
// last d index, the exchange term the first. Group 4 uses B directly and
// exchanges A, whereas group 5 uses A directly and exchanges B.
template<bool VirtualPair, bool Pack>
__global__ void airs_panels(int n, int r, int a, int d, int q, const double* src, double* dst,
                            bool flat) {
  const int k = blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=n) return;
  const int mu = k%r, u = k/r%a, col = k/(r*a);
  const int i = VirtualPair ? col/q : col%d;
  const int j = VirtualPair ? col%q : col/d;
  const int base = k+col*r*a;
  const int direct = base+(VirtualPair ? r*a : 0), exchange = base+(VirtualPair ? 0 : r*a);
  const int last = mu+r*(i+d*(j+q*u));
  const int first = n+mu+r*(flat ? j+q*(i+d*u) : u+a*(j+q*i));
  dst[Pack ? last : direct] = src[Pack ? direct : last];
  dst[Pack ? first : exchange] = src[Pack ? exchange : first];
}

// Groups 4 and 5. Contract both channels with one K and one K^T.
template<bool VirtualPair>
inline void airs_edge(cublasHandle_t h, int r, int t, int a, int d, int q,
                      const double* f, const double* k, const double* airs, const double* mixed,
                      double* yairs, double* ymixed, double* tmp, bool flat=false) {
  const double zero = 0., one = 1.;
  const int rows = r*d*q, n = rows*a, ra2 = 2*r*a;
  const int ldf = VirtualPair ? a : d; // F_xa or F_cx
  const auto forward = VirtualPair ? CUBLAS_OP_N : CUBLAS_OP_T;
  const auto reverse = VirtualPair ? CUBLAS_OP_T : CUBLAS_OP_N;
  double* packed = tmp+(flat ? rows*d : 2*n);
  check(cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,ra2,d*q,t,&one,k,ra2,airs,t,&zero,tmp,ra2));
  airs_panels<VirtualPair,true><<<blocks(n),threads>>>(n,r,a,d,q,tmp,packed,flat);
  check(cudaGetLastError());
  check(cublasDgemm(h,CUBLAS_OP_N,forward,rows,d,a,&one,packed,rows,f,ldf,&one,ymixed,rows));
  if (flat) {
    check(cublasDgemm(h,CUBLAS_OP_N,forward,rows,d,a,&one,packed+n,rows,f,ldf,&zero,tmp,rows));
    exchange_in_place<<<blocks(rows*d),threads>>>(rows,r,d,mixed,ymixed,tmp);
    check(cudaGetLastError());
  } else {
    check(cublasDgemmStridedBatched(h,CUBLAS_OP_N,forward,r,d,a,&one,packed+n,r,r*a,
                                   f,ldf,0,&one,ymixed,r,r*d,q*d));
  }
  check(cublasDgemm(h,CUBLAS_OP_N,reverse,rows,a,d,&one,mixed,rows,f,ldf,&zero,packed,rows));
  if (flat)
    check(cublasDgemm(h,CUBLAS_OP_N,reverse,rows,a,d,&one,tmp,rows,f,ldf,&zero,packed+n,rows));
  else
    check(cublasDgemmStridedBatched(h,CUBLAS_OP_N,reverse,r,a,d,&one,mixed,r,r*d,
                                   f,ldf,0,&zero,packed+n,r,r*a,q*d));
  airs_panels<VirtualPair,false><<<blocks(n),threads>>>(n,r,a,d,q,packed,tmp,flat);
  check(cudaGetLastError());
  check(cublasDgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,t,d*q,ra2,&one,k,ra2,tmp,ra2,&one,yairs,t));
}

inline void apply(cublasHandle_t h, const Data& d, const Vectors& x, Vectors& y, double* scratch,
                  bool flat) {
  pair_edge<true>(h,d.rx,d.rxx,d.na,d.nv,d.nc,d.F_cx,d.K_arbs_arbi,d.K_arbs_arbi_sw,
                  x.arbs,x.arbi,y.arbs,y.arbi,scratch);
  pair_edge<false>(h,d.rh,d.rhh,d.na,d.nc,d.nv,d.F_xa,d.K_risj_airj,d.K_risj_airj_sw,
                   x.risj,x.airj,y.risj,y.airj,scratch);
  airs_edge<true>(h,d.rx,d.rxh,d.na,d.nv,d.nc,d.F_xa,d.K_airs_arbi,
                  x.airs,x.arbi,y.airs,y.arbi,scratch,flat);
  airs_edge<false>(h,d.rh,d.rxh,d.na,d.nc,d.nv,d.F_cx,d.K_airs_airj,
                   x.airs,x.airj,y.airs,y.airj,scratch);
}

} } } }
