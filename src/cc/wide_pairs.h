// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/ladder.h>

#ifdef __CUDACC__
#define CC_WIDE_PAIR_HD __host__ __device__
#else
#define CC_WIDE_PAIR_HD
#endif

namespace bagel { namespace cc { namespace wide {

// Work excludes the input and output doubles and the permanent [pair,Q]
// factors. Once tau is packed, out is idle until the final scatter, even
// when tau and out alias. Borrow it for the Gram or channel tile.
struct PairPlan {
  size_t o=0,v=0,q=0,h=0,p=0,width=0,cols=0,words=0;
  enum class Borrow { none, gram, channels };
  Borrow borrow=Borrow::none;

  PairPlan()=default;
  PairPlan(size_t occ,size_t vir,size_t aux,size_t available,size_t block=4096)
      : o(occ),v(vir),q(aux) {
    if (!o || !v || !q || o>128 || v>8192 || q>8192 || sizeof(size_t)<8) return;
    h=pairs(o); p=pairs(v);
    block=std::min({p,block,size_t(8192)});
    // One complete a and all b<=a must fit in a single strip.
    if (h>8192 || block<v || available<=4*h*p) return;
    const size_t extra=available-4*h*p,xx=o*o*v*v;
    cols=block;
    const size_t normal=extra/(p+2*cols+2*h);
    const size_t gram=std::min(xx/p,extra/(2*cols+2*h));
    const size_t channels=std::min(xx/(2*cols),extra/(p+2*h));
    width=std::min(block,std::max({normal,gram,channels}));
    if (width<v) { width=0; return; }
    if (width>=256 && width<block) width=std::max(v,width/128*128);
    if (normal<width) borrow=gram>=width ? Borrow::gram : Borrow::channels;
    words=4*h*p+2*h*width;
    if (borrow!=Borrow::gram) words+=width*p;
    if (borrow!=Borrow::channels) words+=2*cols*width;
  }
};

namespace pair_detail {

// X and Y use [virtual pair,occupied pair] with the occupied index fast.
struct Pack {
  int o,v,h;
  size_t span;
  const double* tau;
  double* x;
  CC_WIDE_PAIR_HD void operator()(size_t k) const {
    const int ij=k%h,i=first(ij),j=ij-triangular(i);
    const int ab=k/h,a=first(ab),b=ab-triangular(a);
    const double* t=tau+size_t(i*o+j)*v*v;
    const double u=.5*t[a*v+b],w=a==b ? 0. : .5*t[b*v+a];
    x[k]=u+w;
    x[k+span]=a==b ? 0. : u-w;
  }
};

struct Scatter {
  int o,v,h;
  size_t span;
  const double* y;
  double* out;
  CC_WIDE_PAIR_HD void operator()(size_t k) const {
    const int ij=k%h,i=first(ij),j=ij-triangular(i);
    const int ab=k/h,a=first(ab),b=ab-triangular(a);
    double* t=out+size_t(i*o+j)*v*v;
    double* s=out+size_t(j*o+i)*v*v;
    const double plus=y[k],minus=i==j || a==b ? 0. : y[k+span];
    t[a*v+b]=plus+minus;
    if (a!=b) t[b*v+a]=plus-minus;
    if (i!=j) {
      s[b*v+a]=plus+minus;
      if (a!=b) s[a*v+b]=plus-minus;
    }
  }
};

// A complete strip s<=a<e owns ab in [P(s),P(e)). For every c,d<e
// the unordered pairs ac and ad are in that same strip. The other pair
// lies in the prefix [0,P(e)). A few leading rows can be padding.
struct Channels {
  int base,skip,offset,pad,rows,cols;
  size_t span;
  const double* gram;
  double* panel;
  CC_WIDE_PAIR_HD void operator()(size_t k) const {
    // A panel has at most 8192^2 elements. Keep only the address
    // arithmetic into the much larger Gram array at full width.
    const int row=int(k)/cols,col=int(k)-row*cols;
    if (row<skip || col<pad) {
      panel[k]=panel[k+span]=0.;
      return;
    }
    const int ab=base+row,a=first(ab),b=ab-triangular(a);
    const int cd=offset+col,c=first(cd),d=cd-triangular(c);
    const double direct=gram[size_t(packed(b,d))*rows+(packed(a,c)-base)];
    const double exchange=gram[size_t(packed(b,c))*rows+(packed(a,d)-base)];
    panel[k]=direct+exchange;
    panel[k+span]=direct-exchange;
  }
};

struct Commit {
  size_t skip,from,to;
  const double* current;
  double* y;
  CC_WIDE_PAIR_HD void operator()(size_t k) const {
    y[k]=current[k+skip];
    y[k+to]=current[k+skip+from];
  }
};

} // namespace pair_detail

template<class Backend>
void pair_ladder(Backend& B,const PairPlan& l,const double* packed_vv,
                 const double* tau,double* out,double* scratch) {
  if (!l.width) throw std::invalid_argument("Insufficient workspace for paired particle ladder");
  const size_t h=l.h,p=l.p,q=l.q,span=h*p;
  double* x=scratch;
  double* y=x+2*span;
  double* current=y+2*span;
  double* work=current+2*h*l.width;
  double* gram=l.borrow==PairPlan::Borrow::gram ? out : work;
  double* panel=l.borrow==PairPlan::Borrow::channels ? out :
                (l.borrow==PairPlan::Borrow::gram ? work : work+l.width*p);
  B.map(span,pair_detail::Pack{int(l.o),int(l.v),int(h),span,tau,x});
  for (size_t s=0;s<l.v;) {
    const size_t start=pairs(s);
    size_t e=s+1;
    while (e<l.v && pairs(e+1)-start<=l.width) ++e;
    const size_t last=pairs(e),take=last-start;
    // Bound the number of GEMM shapes requiring fresh precision probes.
    // Read a few adjacent packed DF rows rather than gathering factors.
    const size_t rows=std::min({last,l.width,(take+127)/128*128});
    const size_t base=last-rows,skip=start-base;
    for (size_t j=0;j<last;j+=l.cols) {
      const size_t n=std::min({l.cols,p-j,(last-j+1023)/1024*1024});
      B.gemm('N','T',n,rows,q,1.,packed_vv+j*q,packed_vv+base*q,0.,gram+j*rows);
    }
    // Gamma(ab,cd) = Gamma(cd,ab) separately for each sign. The
    // diagonal block contributes once. The off-diagonal blocks update
    // both the new rows and the already initialized earlier rows.
    auto apply=[&](size_t offset,size_t n,size_t pad,bool diagonal) {
      B.map(rows*n,pair_detail::Channels{int(base),int(skip),int(offset),int(pad),int(rows),int(n),
                                         rows*n,gram,panel});
      for (size_t sign=0;sign<2;++sign) {
        const double* a=panel+sign*rows*n;
        const double* b=x+sign*span;
        B.gemm('N','N',rows,h,n,1.,a,b+offset*h,diagonal ? 0. : 1.,current+sign*rows*h);
        if (!diagonal)
          B.gemm('T','N',n,h,rows,1.,a,b+base*h,1.,y+sign*span+offset*h);
      }
    };
    apply(base,rows,skip,true);
    for (size_t j=0;j<start;j+=l.cols) {
      // Extend a short tail to the left. Mask the overlap in both
      // products, keeping every beta=1 write in initialized Y[0:start].
      const size_t n=std::min({l.cols,start,(start-j+1023)/1024*1024});
      const size_t offset=std::min(j,start-n);
      apply(offset,n,j-offset,false);
    }
    B.map(take*h,pair_detail::Commit{skip*h,rows*h,span,current,y+start*h});
    s=e;
  }
  B.map(span,pair_detail::Scatter{int(l.o),int(l.v),int(h),span,y,out});
}

} } }
#undef CC_WIDE_PAIR_HD
