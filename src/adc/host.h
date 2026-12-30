// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/adc/action.h>
#include <src/util/f77.h>

namespace bagel { namespace adc {
struct Host {
  static constexpr bool has_block=false;
  bool block() const { return false; }
  void begin(bool) {}
  bool refine(bool) { return false; }
  template<class... Args> bool direct(Args...) { return false; }
  bool paired(size_t,const double*,const double*,const double*,double*,double*) { return false; }
  void copy(double* dst,const double* src,size_t n) { std::copy_n(src,n,dst); }
  void upload(double* dst,const double* src,size_t n) { std::copy_n(src,n,dst); }
  void download(double* dst,const double* src,size_t n) { std::copy_n(src,n,dst); }
  template<class Op> void each(size_t n,Op op) {
    #pragma omp parallel for if(n>32768)
    for (size_t i=0;i<n;++i) op(i);
  }
  void cis(Cis op) { each(op.n*op.n,op); }
  double fold(size_t n,Fold op,size_t) {
    double sum=0;
    #pragma omp parallel for reduction(+:sum) if(n>32768)
    for (size_t i=0;i<n;++i) sum+=op(i);
    return sum;
  }
  void mm(char ta,char tb,int m,int n,int k,double alpha,const double* a,
          const double* b,double beta,double* c) {
    dgemm_(&tb,&ta,n,m,k,alpha,b,tb=='N'?n:k,a,ta=='N'?k:m,beta,c,n);
  }
  void back(int r,int q,int n,int ld,const double* p,const double* ov,double* h) {
    dgemm_("N","T",q,r,n,1.,ov,q,p,ld,1.,h,q);
  }
  double dot(int n,const double* a,const double* b) { return ddot_(n,a,1,b,1); }
  void add(int n,double f,const double* a,double* b) { daxpy_(n,f,a,1,b,1); }
};
} }
