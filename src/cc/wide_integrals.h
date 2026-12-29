// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/wide.h>
#include <src/cc/solver.h>

namespace bagel { namespace cc { namespace wide {

// Real chemists' integrals (ki|ac) have two independent interchanges.
// These are not the simultaneous interchange of a doubles amplitude.
inline size_t pair_index(size_t i,size_t j) {
  return i>=j ? pairs(i)+j : pairs(j)+i;
}

inline double oovv_value(const Data& d,size_t k,size_t i,size_t a,size_t c) {
  if (!d.oovv_packed) return d.oovv[((k*d.o+i)*d.v+a)*d.v+c];
  return d.oovv[pair_index(k,i)*pairs(d.v)+pair_index(a,c)];
}

// Reuse the uninitialized T buffer. Very small spaces may have fewer
// words than one AO transform panel, which is available as a fallback.
inline void form_oovv(Engine& engine,const Data& d,double* out,double* work,size_t words) {
  const size_t o=d.o,v=d.v,q=d.q,h=pairs(o),p=pairs(v);
  if (!d.oovv_packed) {
    engine.gemm('N','T',o*o,v*v,q,1.,d.oo,d.vv,0.,out);
    return;
  }
  std::unique_ptr<double[]> tmp;
  const size_t minimum=(o+v)*q;
  if (words<minimum) {
    words=minimum;
    tmp.reset(new double[words]);
    work=tmp.get();
  }
  const size_t m=std::min(h,words/q-v),n=std::min(p,words/q-m);
  // Gather consecutive rows in pair order. No O(v^2 q) copy is needed.
  auto gather=[&](size_t width,const double* df,double* dst,size_t first,size_t count) {
    size_t i=0;
    while (pairs(i+1)<=first) ++i;
    for (size_t pos=0;pos<count;++i) {
      const size_t j=first+pos-pairs(i),take=std::min(count-pos,i+1-j);
      std::copy_n(df+(i*width+j)*q,take*q,dst+pos*q);
      pos+=take;
    }
  };
  for (size_t i=0;i<h;i+=m) {
    const size_t a=std::min(m,h-i);
    gather(o,d.oo,work,i,a);
    for (size_t j=0;j<p;j+=n) {
      const size_t b=std::min(n,p-j);
      gather(v,d.vv,work+m*q,j,b);
      engine.gemm('N','T',a,b,q,1.,work,work+m*q,0.,out+i*p+j,q,q,p);
    }
  }
}

// Rebuild only the lower occupied triangle in the expired DF panel.
// With one panel k fixed, the (i,a) rows are contiguous. The two
// occupied orders have exactly the same contraction with the singles.
inline void oovv_product(Engine& engine,const Data& d,const double* singles,
                         double* dst,double* panel) {
  const size_t o=d.o,v=d.v,x=o*v;
  if (!d.oovv_packed) {
    engine.gemm('N','T',o*x,o,v,1.,d.oovv,singles,0.,dst);
    return;
  }
  const size_t tile=std::min(d.tile,std::max(size_t(1),v/2));
  const size_t step=std::min(o,tile*tile*(v*v+pairs(v))/(v*v));
  if (!step) throw std::invalid_argument("Empty occupied-pair panel");
  for (size_t k=0;k<o;++k) {
    for (size_t start=0;start<=k;start+=step) {
      const size_t n=std::min(k+1-start,step);
      #pragma omp parallel for schedule(static) if(n*v*v>=65536)
      for (size_t row=0;row<n*v;++row) {
        const size_t i=start+row/v,a=row%v;
        const double* t=d.oovv+(pairs(k)+i)*pairs(v);
        auto out=panel+row*v;
        std::copy_n(t+pairs(a),a+1,out);
        for (size_t c=a+1;c<v;++c) out[c]=t[pairs(c)+a];
      }
      engine.gemm('N','T',n*v,o,v,1.,panel,singles,0.,dst+(k*o+start)*x);
    }
    for (size_t i=0;i<k;++i) std::copy_n(dst+(k*o+i)*x,x,dst+(i*o+k)*x);
  }
}

inline void build_b(const Data& d,double* b,const double* product,const double* q) {
  const size_t o=d.o,v=d.v,x=o*v;
  #pragma omp parallel for schedule(static) if(x*x>=65536)
  for (size_t row=0;row<x*o;++row) {
    const size_t i=row/x,a=row/o%v,k=row%o;
    for (size_t c=0;c<v;++c)
      b[row*v+c]=product[((c*o+k)*o+i)*v+a]+q[((k*o+i)*v+a)*v+c]+oovv_value(d,k,i,a,c);
  }
}

} } }
