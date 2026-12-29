// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/ladder.h>

#ifdef __CUDACC__
#define CC_PAIR_HD __host__ __device__
#else
#define CC_PAIR_HD
#endif

namespace bagel { namespace cc { namespace paired {

inline bool enabled(size_t o,size_t v) {
  // The two padded panels fit in o²v² and o⁴ for o,v >= 4.
  return o>=4 && v>=4 && o*v>=512;
}

// Each block uses unordered occupied and virtual pairs. The odd channel
// is padded with diagonal zeros, so both products share one batch shape.
struct Integrals {
  int o,v,p;
  size_t span;
  const double* ovov;
  double* out;
  CC_PAIR_HD void operator()(size_t index) const {
    const int kl=index/p,k=first(kl),l=kl-triangular(k);
    const int cd=index%p,c=first(cd),d=cd-triangular(c);
    const double a=ovov[((k*v+c)*o+l)*v+d];
    const double b=ovov[((k*v+d)*o+l)*v+c];
    out[index]=a+b;
    out[index+span]=a-b;
  }
};

struct Dress {
  int o,h;
  const double *oooo,*singles;
  double* out;
  CC_PAIR_HD double bare(int k,int l,int i,int j) const {
    return oooo[((k*o+i)*o+l)*o+j]+singles[((l*o+k)*o+i)*o+j]+singles[((k*o+l)*o+j)*o+i];
  }
  CC_PAIR_HD void operator()(size_t index) const {
    const int kl=index/h,k=first(kl),l=kl-triangular(k);
    const int ij=index%h,i=first(ij),j=ij-triangular(i);
    const double a=bare(k,l,i,j),b=bare(k,l,j,i);
    const double scale=k==l ? .5:1.;
    const size_t odd=index+size_t(h)*h;
    out[index]=scale*(a+b+2.*out[index]);
    out[odd]=(k==l || i==j) ? 0. : a-b+2.*out[odd];
  }
};

struct Accumulate {
  int o,v,p;
  size_t span;
  const double* y;
  double* dst;
  CC_PAIR_HD void operator()(size_t index) const {
    const int ij=index/p,i=first(ij),j=ij-triangular(i);
    const int ab=index%p,a=first(ab),b=ab-triangular(a);
    const double plus=(a==b ? 2.:1.)*y[index];
    const double minus=(a==b || i==j) ? 0.:y[index+span];
    double* t=dst+size_t(i*o+j)*v*v;
    t[a*v+b]+=plus+minus;
    if (a!=b) t[b*v+a]+=plus-minus;
    if (i!=j) {
      double* s=dst+size_t(j*o+i)*v*v;
      s[b*v+a]+=plus+minus;
      if (a!=b) s[a*v+b]+=plus-minus;
    }
  }
};

template<class B> const double* amplitudes(const B& backend) {
  return backend.work+(backend.plan.cached ? 2*backend.l.P*backend.l.P : 0);
}

// Slot sizes are o²v² and o⁴. The particle ladder leaves X+ and X- live.
// Compute H±/(1+delta_kl), then fold 1+delta_ab into *only* the hole
// contribution. No normalization changes to the particle ladder.
template<class B> void hole(B& b,const double* oooo,const double* ovov,const double* singles,
                            double* r,double* panel,double* dressed) {
  const size_t o=b.l.o,v=b.l.v,h=b.l.I,p=b.l.P;
  const double* x=amplitudes(b);
  b.map(h*p,Integrals{int(o),int(v),int(p),h*p,ovov,panel});
  b.batch('N','T',h,h,p,1.,panel,x,0.,dressed,2,h*p,h*p);
  b.map(h*h,Dress{int(o),int(h),oooo,singles,dressed});
  b.batch('T','N',h,p,h,1.,dressed,x,0.,panel,2,h*h,h*p);
  b.map(h*p,Accumulate{int(o),int(v),int(p),h*p,panel,r});
}

// M±[dc,ka]=(kd|ca) ± (kc|da). A column panel can end inside a k block.
template<bool Device> struct Mixed {
  int v,offset,cols;
  size_t span;
  const double* ovvv;
  double* out;
  CC_PAIR_HD void operator()(size_t idx) const {
    const int dc=Device ? idx/cols : idx,d=first(dc),c=dc-triangular(d);
    const int j=Device ? idx%cols : 0;
    for (int col=j;col<(Device ? j+1:cols);++col) {
      const int k=(offset+col)/v,a=(offset+col)%v;
      const double direct=ovvv[((k*v+d)*v+c)*v+a];
      const double exchange=ovvv[((k*v+c)*v+d)*v+a];
      const size_t s=size_t(dc)*cols+col;
      out[s]=direct+exchange;
      out[span+s]=direct-exchange;
    }
  }
};

struct UnpackZ {
  int o,v,offset,cols;
  size_t span;
  const double* y;
  double* z;
  CC_PAIR_HD void operator()(size_t idx) const {
    const int ij=idx/cols,i=first(ij),j=ij-triangular(i);
    const int ka=offset+idx%cols,k=ka/v,a=ka%v;
    const double plus=y[idx],minus=i==j ? 0.:y[span+idx];
    z[((k*o+i)*o+j)*v+a]=plus+minus;
    if (i!=j) z[((k*o+j)*o+i)*v+a]=plus-minus;
  }
};

// P and Q have not been defined yet. Use the larger of the P slot and
// the now dead particle output. The original tau and both packed
// channels remain live, and Q can hold both output panels.
template<class B> size_t panel_words(const B& b) {
  const size_t h=b.l.I,p=b.l.P;
  return b.plan.words-b.plan.gram_words-(b.plan.cached ? 2*p*p : 0)-2*h*p;
}
template<class B> size_t z_width(const B& b) {
  const size_t h=b.l.I,p=b.l.P,x=b.l.x;
  const size_t limit=std::min(std::max(x*x,panel_words(b))/(2*p),x*x/(2*h));
  const size_t chunks=(x+limit-1)/limit;
  return (x+chunks-1)/chunks;
}
template<class B> void z(B& b,const double* ovvv,double* out,double* panel,double* result) {
  const size_t o=b.l.o,v=b.l.v,h=b.l.I,p=b.l.P,x=o*v;
  const size_t step=z_width(b);
  if (2*p*step>x*x) panel=b.work+(b.plan.cached ? 2*p*p : 0)+2*h*p;
  for (size_t start=0;start<x;start+=step) {
    const size_t take=std::min(step,x-start);
    b.map(B::device ? p*take : p,Mixed<B::device>{int(v),int(start),int(take),p*take,ovvv,panel});
    b.batch('N','N',h,take,p,1.,amplitudes(b),panel,0.,result,2,h*p,p*take);
    b.map(h*take,UnpackZ{int(o),int(v),int(start),int(take),h*take,result,out});
  }
}

} } }
#undef CC_PAIR_HD
