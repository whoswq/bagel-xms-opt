// SPDX-License-Identifier: GPL-3.0-or-later
// Link this diagnostic TU in place of cuda_df.o. Reuse the exact production
// cuSOLVER, correction and 20-modulus kernels, with fixed host integrals.
#include <src/df/cuda/df_jk.cu>

namespace bagel::gpu {
namespace {
__global__ void abcd_scale(double* x, const double* d, int q, size_t count) {
  const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i < count) x[i] *= d[i % q];
}
struct OwnedPanels { Buffer<> white, identity; };
}

// Return an effective raw tensor L = W B, paired with the identity.
// All CASSCF consumers, including legacy raw-MO paths, see this same L.
CasDFLease abcd_lease(const double* raw, const double* metric, const double* identity,
                      int n, int q, double cutoff, double fraction, bool spectral) {
  check(cudaSetDevice(0));
  Blas blas;
  check(cublasCreate(&blas.h));
  size_t free, total;
  check(cudaMemGetInfo(&free,&total));
  const size_t budget = size_t(fraction*free);
  const size_t qq = size_t(q)*q, pairs = size_t(n)*(n+1)/2;
  if ((pairs*q+5*qq)*sizeof(double) > budget)
    throw runtime_error("ABCD requires a resident packed tensor and metric workspace");
  auto store = std::make_shared<OwnedPanels>();
  store->white.resize(pairs*q);
  store->identity.upload(identity,qq);
  Buffer<> output(qq), weights(q);
  {
    Buffer<> v;
    v.upload(metric,qq);
    const auto method = spectral ? MetricInverse::Spectral : MetricInverse::FP64;
    coulomb::InverseHalf solver(blas.h,q,method,v.p,budget);
    vector<double> eigen;
    solver.diagonalize(v.p,eigen);
    const int rank = eigen.end()-std::upper_bound(eigen.begin(),eigen.end(),cutoff);
    if (!rank) throw runtime_error("Empty ABCD metric");
    std::cout << "ABCD_METRIC side=gpu rank=" << rank << " naux=" << q
              << " method=" << (spectral ? "spectral20/20" : "Dsyevd/Dsyrk/Dgemm") << std::endl;
    if (spectral) {
      Buffer<> original;
      original.upload(metric,qq);
      coulomb::complete_upper<<<dim3((q+31)/32,(q+31)/32),dim3(32,8)>>>(original.p,q);
      check(cudaGetLastError());
      rhf::oz2::Ops product;
      product.limit = budget;
      const auto result = coulomb::refine_spectral(blas.h,solver,q,rank,cutoff,v,original,output,weights,product);
      std::ostringstream report;
      report << "ABCD_CORRECTION steps=" << result.steps << " initial=" << result.initial << " final=" << result.final;
      std::cout << report.str() << std::endl;
    } else {
      solver.scale(v.p,cutoff);
      solver.reconstruct(v.p,output.p);
    }
  }
  const size_t tile = std::min<size_t>(8192,pairs);
  vector<double> raw_panel(tile*q);
  Buffer<> input(tile*q);
  rhf::oz2::Ops product;
  product.limit = budget;
  product.w = ozaki::Policy::critical;
  bool saved = false;
  size_t first = 0, width = 0;
  const double one=1.,zero=0.;
  for (int nu=0; nu<n; ++nu) {
    for (int mu=0; mu<=nu; ++mu) {
      std::copy_n(raw+size_t(q)*(size_t(n)*nu+mu),q,raw_panel.data()+width*q);
      if (++width<tile && first+width<pairs) continue;
      input.upload(raw_panel.data(),q*width);
      auto dst = store->white.p+first*q;
      if (spectral) {
        product.whiten(blas.h,false,q,int(width),output.p,input.p,dst,&saved,true);
        abcd_scale<<<(width*q+255)/256,256>>>(dst,weights.p,q,width*q);
        check(cudaGetLastError());
      } else {
        check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,q,int(width),q,&one,
                          output.p,q,input.p,q,&zero,dst,q));
      }
      first += width;
      width = 0;
    }
  }
  check(cudaStreamSynchronize(nullptr));
  CasDFLease lease;
  lease.owner=store;
  lease.raw=store->white.p;
  lease.metric=store->identity.p;
  lease.device=0;
  lease.q=q;
  lease.n=n;
  return lease;
}
}  // namespace bagel::gpu
