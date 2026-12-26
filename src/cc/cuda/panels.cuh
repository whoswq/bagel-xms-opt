// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/cuda/ozaki.cuh>

namespace bagel { namespace cc { namespace triples_detail {

inline void panel_holes(cublasHandle_t handle, int o, int ia, int b, int kc, int nj,
                        const double* vir_t, const double* ovoo, long long step_g,
                        double* raw) {
  const double one=1., minus=-1.;
  gpu::check(cublasDgemmStridedBatched(handle,CUBLAS_OP_N,CUBLAS_OP_N,b*kc,ia,o,&minus,
             vir_t,b*kc,0,ovoo,o,step_g,&one,raw,b*kc,1ll*ia*b*kc,nj));
}

// W[j, i, a, b, k, c]. Fold k into c and i into a, using the same
// contiguous destination for both products. A panel of a and b can be
// smaller than the contraction dimension f (the full virtual space).
inline void panel_product(cublasHandle_t handle, int o, int v, int ia, int b, int kc, int nj,
                          const double* occ_t, long long step_t, const double* ovvv,
                          const double* vir_t, const double* ovoo, long long step_g,
                          double* raw, gpu::ozaki::Route* route=nullptr) {
  const double one=1., zero=0.;
  const long long out_stride=1ll*ia*b*kc;
  if (route) {
    // Only (kc,f) at fixed j is immutable. Never reuse across j or
    // across calls, even when the next tile aliases the same address.
    const int stripe=std::min(ia*b,kc>=1024 ? 4096 : 16384);
    for (int j=0;j<nj;++j)
      for (int s=0;s<ia*b;s+=stripe)
        route->gemm(handle,CUBLAS_OP_T,kc,std::min(stripe,ia*b-s),v,
                    occ_t+j*step_t,ovvv+1ll*s*v,raw+j*out_stride+1ll*s*kc,false,s>0);
  } else {
    gpu::check(cublasDgemmStridedBatched(handle,CUBLAS_OP_T,CUBLAS_OP_N,kc,ia*b,v,&one,
               occ_t,v,step_t,ovvv,v,0,&zero,raw,kc,out_stride,nj));
  }
  panel_holes(handle,o,ia,b,kc,nj,vir_t,ovoo,step_g,raw);
}

} } }
