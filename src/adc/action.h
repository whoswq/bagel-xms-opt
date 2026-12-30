// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/adc/solver.h>
#include <iostream>
#include <memory>

namespace bagel { namespace adc {
#ifdef __CUDACC__
#define ADC_HD __host__ __device__
#else
#define ADC_HD
#endif

// Spatial orbitals. Matrices are row-major throughout. A panel has columns
// (j,b) for a consecutive range of occupied j, with all virtuals retained.
struct Amplitudes {
  size_t v,w,first;
  const double *gap,*eri;
  double* t;
  ADC_HD void operator()(size_t p) const {
    const size_t r=p/w, c=p%w;
    const size_t swap=(r-r%v+c%v)*w+c-c%v+r%v;
    t[p]=(2*eri[p]-eri[swap])/(gap[r]+gap[first+c]);
  }
};

struct Symmetrize {
  size_t n;
  double* a;
  ADC_HD void operator()(size_t p) const {
    const size_t r=p/n,c=p%n;
    if (r<c) a[p]=a[c*n+r]=.5*(a[p]+a[c*n+r]);
  }
};

struct Transpose {
  size_t n,m,q;
  const double* a;
  double* b;
  ADC_HD void operator()(size_t p) const {
    const size_t r=p/q;
    b[p]=a[(r%n*m+r/n)*q+p%q];
  }
};

struct Gap {
  const double *d,*a;
  double* b;
  double scale;
  ADC_HD void operator()(size_t p) const { b[p]=scale*d[p]*a[p]; }
};

struct Cross {
  const double *d,*a,*b;
  double* c;
  double scale;
  ADC_HD void operator()(size_t p) const { c[p]=a[p]+scale*d[p]*b[p]; }
};

// S_ia,jb = U_ia,jb + U_jb,ia, with U = W B_ov^T. Combine direct and
// exchange before back-projection. A triangular panel already contains S.
struct Fold {
  size_t v,rows,cols,start;
  const double *d,*u;
  double *p;
  double omega;
  bool full;
  ADC_HD double operator()(size_t k) const {
    const size_t r=k/cols, c=k%cols;
    const size_t i=r-r%v+c%v, j=c-c%v+r%v;
    const double s=u[k]+(full ? u[c*rows+r] : 0.);
    const double e=u[i*cols+j]+(full ? u[j*rows+i] : 0.);
    const double f=1./(omega-d[start+r]-d[c]);
    p[k]=(2*s-e)*f;
    return (full || c>=start ? .5 : 1.)*s*f*p[k];
  }
};

struct Cis {
  size_t n,o,v,q;
  const int* ix;
  const double *d,*oo,*ov,*vv;
  double* h;
  ADC_HD void operator()(size_t k) const {
    const size_t r=ix[k/n],c=ix[k%n];
    const size_t ij=(r/v*o+c/v)*q, ab=(r%v*v+c%v)*q;
    double a=0;
    for (size_t b=0;b<q;++b)
      a+=2*ov[r*q+b]*ov[c*q+b]-oo[ij+b]*vv[ab+b];
    h[k]=a+(r==c ? d[r]:0.);
  }
};
#undef ADC_HD

struct Plan {
  size_t factors=0,work=0,tile=0,spill=0,storage=0;
  bool packed=false;
  bool fit(const Input& in,size_t words,size_t host) {
    *this=Plan{};
    const size_t o=in.o,v=in.v,q=in.q,x=o*v;
    factors=(o*o+x+v*v)*q;
    // Two RI directional factors, 2 ERI panels (also used for the
    // resolvent), T, small Fock blocks, and the CIS trial window.
    const size_t small=o*o+v*v+11*x+q+256*256;
    const size_t base=factors+small+2*x*q;
    if (words<base+3*x*v) return false;
    if (words>=base+x*x+2*x*v) {
      storage=x*x;
      const size_t limit=(words-base-storage)/(2*x*v);
      const size_t panels=(o+limit-1)/limit;
      tile=(o+panels-1)/panels;
    } else {
      // T is symmetric in (ia,jb). Keep diagonal tiles dense and retain
      // just one copy of every rectangular off-diagonal tile.
      for (size_t width=o;width>0;--width) {
        const size_t tail=o%width;
        const size_t triangular=(x*x+((o-tail)*width+tail*tail)*v*v)/2;
        if (base+triangular+2*width*v*x<=words) {
          tile=width;
          storage=triangular;
          packed=true;
          break;
        }
      }
      if (!tile) {
        if (host<x*x) return false;
        spill=x*x;
        const size_t limit=(words-base)/(3*x*v),panels=(o+limit-1)/limit;
        tile=(o+panels-1)/panels;
        storage=tile*v*x;
      }
    }
    work=small+2*x*q+storage+2*tile*v*x;
    return true;
  }
};

// The compressed search uses U for two FP32 panels and reserves the end
// of P for B_ov. Pairing never increases the workspace chosen by Plan.
inline bool compressible(size_t x,size_t v,size_t q,size_t width) {
  return q<=2*width && q<=8192 && v>=32 && double(x)*x*q>=2.e8;
}

enum class PairMode { single, amplitudes, factors, dense };

inline PairMode pairing(const Input& s,const Plan& plan,size_t scratch_bytes,bool cached_vv) {
  const size_t x=s.o*s.v,width=plan.tile*s.v,q=s.q;
  const size_t lp=std::numeric_limits<int>::max();
  if (!s.fast || s.roots<2 || !scratch_bytes || plan.spill || x<1024 || 2*x*q>lp ||
      !compressible(x,s.v,q,width)) return PairMode::single;
  // Two W matrices and B_ov share the last x*x FP32 slot.
  if (!cached_vv && plan.tile==s.o && x>=3*q && 2*x*x<=lp) return PairMode::dense;
  // An in-place response needs at least one row before the packed B_ov.
  if ((2*width-q)*x<q || scratch_bytes<sizeof(float)*x*q) return PairMode::single;
  // With resident B_vv, retain scalar GEMM shapes and share only T reads.
  return cached_vv ? PairMode::amplitudes:PairMode::factors;
}

template<class Engine> class Action final : public Operator {
  Engine& e;
  const Plan l;
  const size_t o,v,q,x;
  double *oo,*ov,*vv,*d,*fo,*fv,*a,*b,*c,*z,*y,*u,*p,*t,*w,*h,*guess_h;
  std::unique_ptr<double[]> host_t;

  // G_ia,jb = 2(ia|jb)-(ib|ja) = (d_ia + d_jb) T_ia,jb. Only store T.
  // For each trial, apply the same panel to two related directions.
  // Off-diagonal blocks of packed T contribute in both orientations.
  template<size_t N>
  void multiply(const double* left,const double* right,double* u1,double* u2) {
    if constexpr (N==1)
      if (l.tile==o && e.paired(x,t,left,right,u1,u2)) return;
    size_t offset=0;
    for (size_t k=0;k<o;k+=l.tile) {
      const size_t start=k*v,n=std::min(o-k,l.tile)*v,rows=l.packed ? start+n:x;
      const double* data=t+(l.spill ? 0:offset);
      if (l.spill) e.upload(t,host_t.get()+start*x,n*x);
      if constexpr (N==2) {
        e.four(l.tile!=o,n,rows,x,data,left,right,u1+start,u2+start,false);
        if (l.packed && start)
          e.four(false,start,n,x,data,left+start,right+start,u1,u2,true);
      } else {
        e.mm('T','N',n,1,rows,1,data,left,0,u1+start);
        e.mm('T','N',n,1,rows,1,data,right,0,u2+start);
        if (l.packed && start) {
          e.mm('N','N',start,1,n,1,data,left+start,1,u1);
          e.mm('N','N',start,1,n,1,data,right+start,1,u2);
        }
      }
      offset+=n*rows;
    }
  }

 public:
  Action(Engine& engine,const Input& in,Plan plan,double* df,double* mem)
    : e(engine),l(plan),o(in.o),v(in.v),q(in.q),x(o*v),
      oo(df),ov(oo+o*o*q),vv(ov+x*q),d(mem),fo(d+x),fv(fo+o*o),
      a(fv+v*v),b(a+2*x),c(b+2*x),z(c+2*x),y(z+2*x),u(y+2*x),p(u+l.tile*v*x),
      t(p+l.tile*v*x),w(t+l.storage),h(w+x*q),
      guess_h(h+x*q+q),host_t(l.spill ? new double[l.spill] : nullptr) {
    e.upload(d,in.gap.data(),x);
  }
  bool refine(bool enable) override { return e.refine(enable); }
  double prepare() {
    double corr=0;
    size_t offset=0;
    for (size_t k=0;k<o;k+=l.tile) {
      const size_t start=k*v, n=std::min(o-k,l.tile)*v;
      double* amp=l.packed ? p : t+(!l.spill ? start*x:0);
      e.mm('N','T',x,n,q,1,ov,ov+start*q,0,u);
      e.each(n*x,Amplitudes{v,n,start,d,u,amp});
      corr-=e.dot(n*x,u,amp);
      // [i a j b] directly exposes both free indices i and b.
      e.mm('N','T',o,o,v*n,1,u,amp,k ? 1:0,fo);
      e.mm('T','N',v,v,o*n,1,u,amp,k ? 1:0,fv);
      if (l.packed) {
        const size_t take=n*(start+n);
        e.copy(t+offset,amp,take);
        offset+=take;
      }
      if (l.spill) e.download(host_t.get()+start*x,t,n*x);
    }
    e.each(o*o,Symmetrize{o,fo});
    e.each(v*v,Symmetrize{v,fv});
    if (!std::isfinite(corr)) throw std::runtime_error("Nonfinite ADC(2) MP2 energy");
    return corr;
  }
  Vector guess(const std::vector<int>& ix) override {
    const size_t n=ix.size();
    Vector m(n*n);
    e.cis(Cis{n,o,v,q,ix.data(),d,oo,ov,vv,guess_h});
    e.download(m.data(),guess_h,m.size());
    return m;
  }
  bool block() const override { return e.block(); }
  double apply(const double* in,double omega,double* out,bool exact) override {
    double norm;
    Trial trial[]={{in,omega,out,norm}};
    apply_columns(trial,exact);
    return norm;
  }
  void apply2(const double* x0,double w0,double* y0,double& n0,
              const double* x1,double w1,double* y1,double& n1) override {
    if constexpr (Engine::has_block) {
      if (block()) {
        Trial trials[]={{x0,w0,y0,n0},{x1,w1,y1,n1}};
        return apply_columns(trials,false);
      }
    }
    Operator::apply2(x0,w0,y0,n0,x1,w1,y1,n1);
  }

 private:
  struct Trial {
    const double* input;
    double omega;
    double* output;
    double& norm;
  };

  // The singles algebra is identical for one and two Davidson trials.
  // Only the layout and the folded doubles product depend on the width.
  template<size_t N>
  void apply_columns(Trial (&trials)[N],bool exact) {
    static_assert(N==1 || N==2);
    e.begin(exact);
    for (size_t i=0;i<N;++i) e.upload(z+i*x,trials[i].input,x);
    for (size_t i=0;i<N*x;i+=x) e.each(x,Gap{d,z+i,a+i,1});
    multiply<N>(z,a,b,c);
    // b=T X, c=T d X. -(TG+GT)X/2 = -(T(c+2db)+dTb)/2.
    for (size_t i=0;i<N*x;i+=x) e.each(x,Cross{d,c+i,b+i,y+i,2});
    multiply<N>(y,b,a,c);
    for (size_t i=0;i<N*x;i+=x) {
      e.each(x,Cross{d,a+i,c+i,b+i,1});
      e.each(x,Gap{d,z+i,y+i,1});
    }
    e.add(N*x,-.5,b,y);

    // Reuse C_iaQ = sum_k X_ka B_kiQ in CIS exchange and W. Two trials
    // occupy contiguous W,H and borrow the idle U,P panels for permutations.
    for (size_t i=0;i<N*x;i+=x) linear(z+i,y+i,N==1 ? h:u,w+i*q);
    size_t rows=o;
    if constexpr (N==2) {
      if (e.bundle_vv()) rows=2*o;
    }
    for (size_t i=0;i<N*x;i+=rows*v) {
      e.mm('N','T',rows,v,v*q,-1,w+i*q,vv,1,y+i);
      e.mm('N','N',rows,v*q,v,1,z+i,vv,-1,w+i*q);
    }
    if constexpr (N==2) {
      e.fold_pair(o,v,q,l.tile,d,ov,w,u,p,trials[0].omega,trials[1].omega,
                  trials[0].norm,trials[1].norm);
    } else {
      trials[0].norm=fold_single(trials[0].omega);
    }
    const double* response=N==1 ? h:w;
    double* temp=N==1 ? w:u;
    for (size_t i=0;i<N*x;i+=rows*v)
      e.mm('N','T',rows,v,v*q,1,response+i*q,vv,1,y+i);
    for (size_t i=0;i<N*x;i+=x) {
      e.each(x*q,Transpose{o,v,q,response+i*q,temp});
      e.mm('N','T',o,v,o*q,-1,oo,temp,1,y+i);
    }
    for (size_t i=0;i<N;++i) e.download(trials[i].output,y+i*x,x);
  }

  void linear(double* input,double* output,double* temp,double* direction) {
    e.mm('N','N',o,v,o,1,fo,input,1,output);
    e.mm('N','N',o,v,v,1,input,fv,1,output);
    double* rho=h+x*q;
    e.mm('T','N',q,1,x,1,ov,input,0,rho);
    e.mm('N','N',x,1,q,2,ov,rho,1,output);
    e.mm('T','N',v,o*q,o,1,input,oo,0,temp);
    e.each(x*q,Transpose{v,o,q,temp,direction});
  }

  double fold_single(double omega) {
    double norm=0;
    if (e.direct(o,v,q,l.tile,d,ov,w,u,p,h,omega,norm)) return norm;
    if (l.tile==o) {
      e.mm('N','T',x,x,q,1,w,ov,0,u);
      norm=e.fold(x*x,Fold{v,x,x,0,d,u,p,omega,true},x);
      e.mm('N','N',x,q,x,1,p,ov,0,h);
    } else {
      // Lower triangle in occupied blocks. Immediately apply each
      // off-diagonal block in both directions; no doubles history.
      for (size_t i=0;i<o;i+=l.tile) {
        const size_t r=i*v,n=std::min(o-i,l.tile)*v,m=r+n;
        e.mm('N','T',n,m,q,1,w+r*q,ov,0,u);
        e.mm('N','T',n,m,q,1,ov+r*q,w,1,u);
        norm+=e.fold(n*m,Fold{v,n,m,r,d,u,p,omega,false},x);
        e.mm('N','N',n,q,m,1,p,ov,0,h+r*q);
        if (r) e.back(r,q,n,m,p,ov+r*q,h);
      }
    }
    return norm;
  }
};
} }
