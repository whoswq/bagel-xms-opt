// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/solver.h>
#ifdef __CUDACC__
#define CC_HD __host__ __device__
#else
#define CC_HD
#endif

namespace bagel { namespace cc {

// Virtual ladder sum_cd (ac|bd) tau_ij^cd. Store the sum and difference
// channels on unordered pairs. The diagonal's exchange contribution is zero.
struct LadderPlan {
  size_t tile=0, words=0, gram_words=0;
  bool cached=false;
  const char* name() const {return cached ? "pair_cache" : gram_words ? "gram_cache" : "df_stripe";}
  LadderPlan(const Layout& l, size_t budget, bool allow_gram=false) {
    const size_t p=l.P, v=l.v;
    const size_t pairs_work=4*l.I*p;
    // Packed DF + Gram. The packed factors alias the eventual +/- matrices.
    const size_t build=p*p + std::max(2*p*p,p*l.q);
    const size_t resident=std::max(build,2*p*p+pairs_work);
    if (resident<=budget) {
      tile=v;
      words=resident;
      cached=true;
    } else if (allow_gram && p*p+std::max(p*l.q,pairs_work+2*v*p)<=budget) {
      // Reorder a tile of the packed Gram per action. The suffix holding
      // the Gram must remain untouched by paired Z's scratch panels.
      gram_words=p*p;
      tile=std::min(v,(budget-gram_words-pairs_work)/(2*v*p));
      words=gram_words+std::max(p*l.q,pairs_work+2*tile*v*p);
    } else {
      // Only (a c | b d) for a contiguous stripe of a is reconstructed.
      // No O(v^4) PCIe stream and no per-iteration integral downloads.
      const size_t stripe=v*v*v+2*v*p;
      if (budget>pairs_work) tile=std::min(v,(budget-pairs_work)/stripe);
      words=pairs_work+tile*stripe;
    }
  }
};

CC_HD inline int triangular(int a) { return a*(a+1)/2; }
CC_HD inline int packed(int a,int b) { return a>b ? triangular(a)+b : triangular(b)+a; }
CC_HD inline int first(int p) { return int((::sqrt(8.*p+1.)-1.)*.5); }

struct PackVV {
  int v,q;
  const double* vv;
  double* out;
  CC_HD void operator()(size_t k) const {
    const int p=k/q, a=first(p), b=p-triangular(a);
    out[k]=vv[(size_t(a)*v+b)*q+k%q];
  }
};

struct Channels {
  int v,p,offset,start;
  size_t span;
  const double* gram;
  double* out;
  int extent=0;
  int origin=0;
  // A triangular SYRK writes the lower triangle in row-major order.
  CC_HD double pair_value(int i,int j) const {
    return start==-2 && i<j ? gram[size_t(j)*p+i] : gram[size_t(i)*p+j];
  }
  CC_HD void operator()(size_t k) const {
    const int ab=k/p+offset, cd=k%p, a=first(ab), b=ab-triangular(a);
    const int c=first(cd), d=cd-triangular(c);
    double direct,exchange;
    if (start<0) {
      direct=pair_value(packed(a,c),packed(b,d));
      exchange=pair_value(packed(a,d),packed(b,c));
    } else {
      const int cols=extent ? extent : v;
      direct=gram[((size_t(a-start)*v+c)*cols+b-origin)*v+d];
      exchange=gram[((size_t(a-start)*v+d)*cols+b-origin)*v+c];
    }
    out[k]=direct+exchange;
    out[k+span]=direct-exchange;
  }
};

struct PackTau {
  int o,v,p;
  size_t span;
  const double* tau;
  double* out;
  CC_HD void operator()(size_t k) const {
    const int ij=k/p, i=first(ij), j=ij-triangular(i);
    const int ab=k%p, a=first(ab), b=ab-triangular(a);
    const double* t=tau+size_t(i*o+j)*v*v;
    out[k]=.5*(t[a*v+b]+(a==b ? 0. : t[b*v+a]));
    out[k+span]=.5*(t[a*v+b]-t[b*v+a]);
  }
};

struct Scatter {
  int o,v,rows,offset;
  size_t span;
  const double* y;
  double* dst;
  CC_HD void operator()(size_t k) const {
    const int ij=k/rows, i=first(ij), j=ij-triangular(i);
    const int ab=k%rows+offset, a=first(ab), b=ab-triangular(a);
    double* t=dst+size_t(i*o+j)*v*v;
    double* s=dst+size_t(j*o+i)*v*v;
    const double plus=y[k], minus=i==j ? 0. : y[k+span];
    t[a*v+b]=plus+minus;
    t[b*v+a]=plus-minus;
    if (i!=j) {
      s[b*v+a]=plus+minus;
      s[a*v+b]=plus-minus;
    }
  }
};

template<class Backend>
void prepare_ladder(Backend& B, const Layout& l, const double* vv, double* work) {
  const size_t p=l.P;
  double* gram=work+(B.plan.gram_words ? B.plan.words-B.plan.gram_words : std::max(2*p*p,p*l.q));
  B.map(p*l.q,PackVV{int(l.v),int(l.q),vv,work});
  B.gemm('N','T',p,p,l.q,1.,work,work,0.,gram);
  if (B.plan.cached) B.map(p*p,Channels{int(l.v),int(p),0,-1,p*p,gram,work});
}

template<class Backend>
void ladder_product(Backend& B, const Layout& l, const LadderPlan& plan, const double* vv,
                    double* work, double* dst, const double* tau) {
  const size_t p=l.P, h=l.I, v=l.v;
  double* x=work+(plan.cached ? 2*p*p : 0);
  double* y=x+2*h*p;
  B.map(h*p,PackTau{int(l.o),int(v),int(p),h*p,tau,x});
  for (size_t a=0; a<v; a+=plan.tile) {
    const size_t width=std::min(plan.tile,v-a), offset=pairs(a), rows=pairs(a+width)-offset;
    double* channels=work;
    if (plan.gram_words) {
      channels=y+2*h*p;
      const double* gram=work+plan.words-plan.gram_words;
      B.map(rows*p,Channels{int(v),int(p),int(offset),-1,rows*p,gram,channels});
    } else if (!plan.cached) {
      channels=y+2*h*p;
      double* gram=channels+2*rows*p;
      B.gemm('N','T',width*v,v*v,l.q,1.,vv+a*v*l.q,vv,0.,gram);
      B.map(rows*p,Channels{int(v),int(p),int(offset),int(a),rows*p,gram,channels});
    }
    B.batch('N','T',h,rows,p,1.,x,channels,0.,y,2,h*p,rows*p);
    B.map(h*rows,Scatter{int(l.o),int(v),int(rows),int(offset),h*rows,y,dst});
  }
}

} }
#undef CC_HD
