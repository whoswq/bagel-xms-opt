// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/eom.h>
#include <src/util/f77.h>

namespace bagel { namespace cc { namespace eom {
struct HostVectors {
  static constexpr bool device=false;
  template<class F> void map(size_t n,F fn) {
    #pragma omp parallel for schedule(static) if(n>=2048)
    for (size_t i=0;i<n;++i) fn(i);
  }
  void gemm(char a,char b,int m,int n,int k,double alpha,const double* x,const double* y,
            double beta,double* z) {
    dgemm_(&b,&a,n,m,k,alpha,y,b=='N'?n:k,x,a=='N'?k:m,beta,z,n);
  }
  void zero(double* d,size_t n) { std::fill_n(d,n,0.); }
  void copy(double* d,const double* s,size_t n) { std::copy_n(s,n,d); }
  void put(double* d,const double* s,size_t n) { copy(d,s,n); }
  void get(double* d,const double* s,size_t n) { copy(d,s,n); }
};
} } }
