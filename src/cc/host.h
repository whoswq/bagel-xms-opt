// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/iterate.h>
#include <src/util/f77.h>

namespace bagel { namespace cc {
struct Host {
  static constexpr bool device=false;
  const Layout& l;
  const double* g;
  const LadderPlan& plan;
  double* work;

  void start_iterations() {}
  bool refine(double,double,bool) { return false; }
  void gemm(char a,char b,int m,int n,int k,double alpha,const double* A,const double* B,double beta,double* C) {
    dgemm_(&b,&a,n,m,k,alpha,B,b=='N'?n:k,A,a=='N'?k:m,beta,C,n);
  }
  void batch(char a,char b,int m,int n,int k,double alpha,const double* A,const double* B,double beta,double* C,
             size_t count,size_t stride_a,size_t stride_b) {
    for (size_t i=0;i<count;++i)
      gemm(a,b,m,n,k,alpha,A+stride_a*i,B+stride_b*i,beta,C+size_t(m)*n*i);
  }
  template<class F> void map(size_t n, F fn) {
    #pragma omp parallel for schedule(static) if(n>=2048)
    for (size_t i=0;i<n;++i) fn(i);
  }
  void ladder(double* dst,const double* tau) {
    ladder_product(*this,l,plan,g+l.vv,work,dst,tau);
  }
  double update(const double* t,const double* r,double* candidate,double* errors,int slot,int size,double* column) {
    double* error=errors+slot*l.n;
    const int o=l.o,v=l.v,x=l.x;
    for (int ia=0;ia<x;++ia) {
      candidate[ia]=r[ia]/(g[ia/v]-g[o+ia%v]);
      error[ia]=candidate[ia]-t[ia];
    }
    const double* eri=g+l.ovov;
    double corr=0;
    #pragma omp parallel for collapse(2) reduction(+:corr) schedule(static) if(l.n>=16384)
    for (int i=0;i<o;++i)
      for (int j=0;j<o;++j)
        for (int a=0;a<v;++a) {
          const int start=x+((i*o+j)*v+a)*v;
          const double e=g[i]+g[j]-g[o+a];
          #pragma omp simd reduction(+:corr)
          for (int b=0;b<v;++b) {
            const int k=start+b;
            candidate[k]=r[k]/(e-g[o+b]);
            error[k]=candidate[k]-t[k];
            corr+=(2*eri[(i*v+a)*x+j*v+b]-eri[(i*v+b)*x+j*v+a])*(t[k]+t[i*v+a]*t[j*v+b]);
          }
        }
    dgemv_("T",l.n,size,1.,errors,l.n,error,1,0.,column,1);
    return corr;
  }
  void mix(const double* history,int size,const double* weights,double* t) {
    dgemv_("N",l.n,size,1.,history,l.n,weights,1,0.,t,1);
  }
};
} }
