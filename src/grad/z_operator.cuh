// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/cuda/ozaki.cuh>
#include <src/util/math/cas_response.h>
#include <climits>
#include <cstring>
#include <iostream>
#include <sstream>

namespace bagel { namespace cas_response {
namespace {

// G[j,i,{u,v}] = sum_q F[q,j,i] D[q,u,v]. Only the AO pair is
// symmetric. Each CTA owns one output, with a fixed reduction order.
__global__ void apply_z_pairs(int n, int o, const double* g, const double* z, double* out) {
  const int v = blockIdx.x % n, i = blockIdx.x / n;
  z += size_t(blockIdx.y)*n*o;
  double sum = 0.;
  for (int r = threadIdx.x; r < n*o; r += blockDim.x) {
    const int u = r/o, j = r%o;
    const size_t hi = max(u,v), pair = hi*(hi+1)/2 + min(u,v);
    sum += g[j+o*(i+size_t(o)*pair)] * z[u+n*j];
  }
  __shared__ double sums[128];
  const int t = threadIdx.x;
  sums[t] = sum;
  __syncthreads();
  for (int k=64; k; k/=2) {
    if (t < k) sums[t] += sums[t+k];
    __syncthreads();
  }
  if (!t) out[blockIdx.x + size_t(blockIdx.y)*n*o] += 2.*sums[0];
}

// Both registrations must outlive every use. No pointer-keyed cache
// survives a Z solve, including the case of a reused host allocation.
struct ZOperator {
  const Immutable *left=nullptr, *right=nullptr;
  gpu::Buffer<> matrix;
  int aux=0, basis=0, occ=0;
  size_t calls=0;

  bool matches(const Immutable* f, const Immutable* d, int e, int n, int o) const {
    return left==f && right==d && aux==e && basis==n && occ==o;
  }

  template<class Context>
  bool build(Context& x, const Immutable* f, const Immutable* d, int e, int n, int o,
             const double* fdj, const double* df, size_t nz) {
    if (left) return matches(f,d,e,n,o) && matrix.p;
    if (!f || !d || f==d || o>INT_MAX/o || n>(INT_MAX-128)/o) return false;
    const size_t pairs = size_t(n)*(n+1)/2;
    const int oo = o*o;
    const size_t room = x.cap-x.pinned;
    // The product replaces repeated contractions over auxiliaries. Avoid
    // small products and retain space for halfj, the trial and fullz.
    if (pairs>room/oo || double(pairs)*oo*e<5.e8 || oo>4.*e) return false;
    const size_t words = pairs*oo;
    const int tile = std::min<size_t>(pairs,4096);
    const size_t panel = size_t(e)*(oo+tile);
    if (std::max(panel, size_t(e)*o*(n+size_t(4)*o)+2*nz)>room-words) return false;
    left=f; right=d; aux=e; basis=n; occ=o;
    for (int v=0;v<n;++v)
      for (int u=0;u<v;++u)
        if (std::memcmp(df+size_t(e)*(u+size_t(n)*v),df+size_t(e)*(v+size_t(n)*u),size_t(e)*8)) {
          std::cout << "CAS_RESPONSE_Z_PAIRS backend=direct reason=asymmetric" << std::endl;
          return false;
        }

    gpu::check(cudaSetDevice(x.opt.device));
    if (x.scratch.count>panel) x.scratch.clear();
    if (!x.reserve(panel)) return false;
    matrix.resize(words);
    x.pinned+=words;
    x.peak=std::max(x.peak,x.pinned+panel);
    double* a=x.scratch.p;
    double* b=a+size_t(e)*oo;
    x.upload(a,fdj,size_t(e)*oo);
    gpu::ozaki::Route route(1,(room-words-panel)*8,x.opt.moduli);
    int u=0, v=0;
    for (size_t start=0;start<pairs;) {
      const int count=std::min<size_t>(tile,pairs-start);
      for (int col=0;col<count;) {
        const int take=std::min(v+1-u,count-col);
        x.upload(b+size_t(e)*col,df+size_t(e)*(u+size_t(n)*v),size_t(e)*take);
        u+=take;
        col+=take;
        if (u>v) { u=0; ++v; }
      }
      route.gemm(x.blas.h,CUBLAS_OP_T,oo,count,e,a,b,matrix.p+start*oo,false,start!=0);
      start+=count;
    }
    x.peak=std::max(x.peak,x.pinned+panel+(route.bytes()+7)/8);
    const auto& stats=route.stats;
    std::ostringstream log;
    log << "CAS_RESPONSE_Z_PAIRS backend=" << (stats.ozaki_calls ? "ozaki" : "fp64")
        << " aux=" << e << " pairs=" << pairs << " occ=" << o
        << " bytes=" << words*8 << " scratch_bytes=" << panel*8+route.bytes()
        << " moduli=" << (stats.ozaki_calls ? x.opt.moduli : 0) << " requested=" << x.opt.moduli << " int8_calls=" << stats.ozaki_calls
        << " fp64_calls=" << stats.fp64_calls << " reuse=" << stats.ozaki_reuse
        << " probes=" << stats.ozaki_probes << " rejected=" << stats.ozaki_rejected
        << " error=" << stats.ozaki_error << " ratio=" << stats.ozaki_ratio;
    std::cout << log.str() << std::endl;
    return true;
  }
};
} // namespace
} } // namespace bagel::cas_response
