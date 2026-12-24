// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/multi/casscf/cuda/ci/plan.h>

namespace bagel { namespace gpu {
#include <src/multi/casscf/cuda/ci/gram_kernels.cuh>
} }

namespace bagel { namespace cas_response {
namespace {

// Packed [rows,m] and [rows,n] panels, one pair per root. The caller owns
// the partial sums and one additional output slot for the measured trial.
struct ZGram {
  int rows, m, n, roots;

  int tiles() const { return ((m+7)/8)*((n+7)/8); }
  size_t count() const { return size_t(roots)*m*n; }

  int choose(Context& x,size_t room) const {
    int warp,sm,blocks;
    check(cudaDeviceGetAttribute(&warp,cudaDevAttrWarpSize,x.opt.device));
    if (warp!=32) return 0;
    check(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,x.opt.device));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,gpu::ci_gram::partial<false>,128,0));
    const int limit=std::min({int(room/count())-1,(rows+31)/32,65535,INT_MAX/(m*n)});
    return gpu::plan::gram_splits(rows,roots*tiles(),sm*blocks*4,warp,limit);
  }

  void multiply(int splits,const double* left,const double* right,double* parts,double* out) const {
    const int chunk=((rows+32*splits-1)/(32*splits))*32;
    gpu::ci_gram::partial<false><<<dim3((tiles()+3)/4,splits,roots),128,0,cudaStreamPerThread>>>(
        m,n,rows,left,rows*m,right,rows*n,parts,chunk);
    gpu::ci_gram::finish<false><<<dim3((m*n+255)/256,roots),256,0,cudaStreamPerThread>>>(
        m,m*n,splits,parts,out);
    check(cudaGetLastError());
  }

  // Compare CI roots before weighting. The orbital back transform has a
  // single pair of panels and checks each occupied column separately.
  enum class Audit { Roots, OccupiedColumns };
  template<class Library,class Split>
  bool probe(Context& x,Audit audit,int splits,double* parts,double* out,
             Library library,Split split) const {
    const size_t words=count();
    double* candidate=parts+words*splits;
    const auto stamp=[] {
      check(cudaStreamSynchronize(cudaStreamPerThread));
      return gpu::Clock::now();
    };
    const auto start=stamp();
    library();
    const auto mid=stamp();
    split(candidate);
    const auto end=stamp();
    const double base=std::chrono::duration<double,std::micro>(mid-start).count();
    const double test=std::chrono::duration<double,std::micro>(end-mid).count();

    const bool columns=audit==Audit::OccupiedColumns;
    vector<double> ref,tested;
    if (columns) {
      // The orbital caller guarantees room in its normal slice download.
      x.result.resize(2*words);
    } else {
      ref.resize(words);
      tested.resize(words);
    }
    double* a=columns ? x.result.data() : ref.data();
    double* b=columns ? a+words : tested.data();
    check(cudaMemcpyAsync(a,out,words*sizeof(double),cudaMemcpyDeviceToHost,cudaStreamPerThread));
    check(cudaMemcpyAsync(b,candidate,words*sizeof(double),cudaMemcpyDeviceToHost,cudaStreamPerThread));
    check(cudaStreamSynchronize(cudaStreamPerThread));
    x.d2h+=2*words;
    ++x.output_syncs;

    double error=0.;
    bool nonzero=false;
    const size_t width=columns ? m : m*n;
    for (size_t start=0;start<words;start+=width) {
      double xx=0.,yy=0.,dd=0.;
      for (size_t i=start;i<start+width;++i) {
        xx+=a[i]*a[i]; yy+=b[i]*b[i]; dd+=(a[i]-b[i])*(a[i]-b[i]);
      }
      nonzero|=xx>0.;
      error=std::isfinite(xx+yy+dd) ? std::max(error,std::sqrt(dd/std::max({1.,xx,yy}))) : INFINITY;
    }
    const bool use=(!columns || nonzero) && error<=1.e-12 && test>0. && test<.9*base;
    if (columns)
      std::printf("CAS_RESPONSE_Z_FULLZ rows=%d basis=%d occ=%d splits=%d selected=%s blas_us=%.3f split_us=%.3f error=%.3g\n",
                  rows,m,n,splits,use?"split":"cublas",base,test,error);
    else
      std::printf("CAS_RESPONSE_Z_GRAM rows=%d roots=%d splits=%d selected=%s blas_us=%.3f split_us=%.3f error=%.3g\n",
                  rows,roots,splits,use?"split":"cublas",base,test,error);
    if (use)
      check(cudaMemcpyAsync(out,candidate,words*sizeof(double),cudaMemcpyDeviceToDevice,cudaStreamPerThread));
    return use;
  }
};
} // namespace
} } // namespace bagel::cas_response
