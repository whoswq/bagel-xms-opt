// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/cuda/runtime.cuh>
#include <cmath>
#include <cstdio>

// Identical gauge for fixed-orbital checks. Across orbital updates this
// diagnoses the transported guess, not the physical wavefunction overlap.
inline void check_overlap(FILE* out,cublasHandle_t blas,int n,int roots,double* a,double* b) {
  using namespace bagel::gpu;
  Buffer<> gram(roots*roots);
  vector<double> g(roots*roots);
  auto dot=[&](double* u,double* v) {
    const double one=1.,zero=0.;
    check(cublasDgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,roots,roots,n,&one,u,n,v,n,&zero,gram.p,roots));
    gram.download(g.data(),g.size());
    for (double y:g) if (!std::isfinite(y)) throw runtime_error("Invalid overlap");
  };
  for (auto* data:{a,b}) {
    dot(data,data);
    double sum=0.;
    for (int i=0;i<roots*roots;++i) {
      const double err=g[i]-double(i%(roots+1)==0);
      sum+=err*err;
    }
    std::fprintf(out,"orthogonality_error=%.12g\n",std::sqrt(sum));
    if (sum>roots*1.e-24) throw runtime_error("CSF roots are not orthogonal");
  }
  dot(a,b);
  double tr=0.;
  for (int i=0;i<roots;++i) {
    double retained=0.;
    for (int j=0;j<roots;++j) {
      const double z=g[i+j*roots];
      std::fprintf(out,"% .9f ",z);
      retained+=z*z;
    }
    std::fprintf(out,"weight=%.12g\n",retained);
    tr+=retained;
  }
  std::fprintf(out,"mean_retained=%.12g\n",tr/roots);
}
