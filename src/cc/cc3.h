// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/solver.h>

#ifdef __CUDACC__
#define CC3_HD __host__ __device__
#else
#define CC3_HD
#endif

namespace bagel { namespace cc { namespace cc3 {

inline size_t numerator_words(const Layout& l) {
  return l.x*(l.o*l.o+l.v*l.v);
}
inline size_t panel_words(const Layout& l) {
  return l.x*l.x+2*numerator_words(l);
}
inline size_t dress_words(const Layout& l) {
  return l.q*(l.o+l.v)*(l.o+l.v);
}
// The transformed DF factors must survive until the derivative is built.
// (jb|kc) is invariant under T1, so its derivative needs no storage.
inline size_t response_extra(const Layout& l) {
  return dress_words(l)+2*numerator_words(l);
}

// T1-transformed chemists' integrals. The electron pairs may still be
// exchanged, but the two indices of one pair are no longer equivalent.
// The effective hole contraction includes half the Fock contribution,
// since the final simultaneous pair interchange adds it a second time.
struct Panels {
  double *pairs, *vvvo, *ovoo, *ovvv, *ooov, *scratch;
  Panels(const Layout& l,double* p,bool derivative=false)
    : pairs(derivative ? nullptr : p),vvvo(derivative ? p : p+l.x*l.x),ovoo(vvvo+l.x*l.v*l.v),
      ovvv(ovoo+l.x*l.o*l.o),ooov(ovvv+l.x*l.v*l.v),scratch(ooov+l.x*l.o*l.o) {}
  Panels tangent(const Layout& l) const { return Panels(l,scratch+dress_words(l),true); }
};

struct Pack {
  int o,v;
  const double* eri;
  double* pairs;
  CC3_HD void operator()(size_t n) const {
    const int bc=n%(v*v),jk=n/(v*v);
    pairs[n]=eri[((jk%o*v+bc/v)*o+jk/o)*v+bc%v]; // [k,j,b,c] = (jb|kc)
  }
};
struct Fock {
  int o,v;
  const double *eri,*f,*t;
  double* dst;
  CC3_HD void operator()(size_t n) const {
    const int k=n/v,c=n%v,x=o*v;
    double sum=f ? f[n] : 0.;
    for (int ld=0;ld<x;++ld)
      sum+=(2*eri[n*x+ld]-eri[(k*v+ld%v)*x+ld/v*v+c])*t[ld];
    dst[n]=sum;
  }
};
struct Hole {
  int o,v;
  const double *src,*f;
  double* out;
  CC3_HD void operator()(size_t n) const {
    const int k=n/(o*o*v),j=n/(o*v)%o,l=n/v%o,c=n%v;
    out[n]+=(src ? src[((k*v+c)*o+j)*o+l] : 0.)-(j==l ? .5*f[k*v+c] : 0.);
  }
};
struct Particle {
  int v;
  const double* src;
  double* out;
  CC3_HD void operator()(size_t n) const {
    const int k=n/(v*v*v), db=n/v%(v*v), c=n%v;
    out[n]+=src[(k*v+c)*v*v+db];
  }
};
struct Add {
  const double* src;
  double* out;
  CC3_HD void operator()(size_t n) const { out[n]+=src[n]; }
};
struct SubtractTranspose {
  int m,n,q;
  const double* src;
  double* dst;
  CC3_HD void operator()(size_t i) const {
    const int a=i/(n*q),b=i/q%n;
    dst[i]-=src[(b*m+a)*q+i%q];
  }
};
struct TransposeOO {
  int o,q;
  double* x;
  CC3_HD void operator()(size_t i) const {
    const int m=i/(o*q),j=i/q%o;
    if (m<j) {
      const int k=(j*o+m)*q+i%q;
      const double tmp=x[i];
      x[i]=x[k];
      x[k]=tmp;
    }
  }
};

// Paul et al., doi:10.1021/acs.jctc.0c00686, Algorithm 1. Build only the
// changed blocks, never a four-virtual integral or a full triples tensor.
template<class Backend>
void dress(Backend& B,const Layout& l,const double* g,const double* t,Panels p) {
  const int o=l.o,v=l.v,q=l.q,x=l.x,oo=o*o,vv=v*v;
  B.map(l.x*l.x,Pack{o,v,g+l.ovov,p.pairs});
  // Feedback uses (db|kc) and (jl|kc). Only one orbital changes in
  // each of these. Reuse the same packed ovov for the two products.
  B.map(x,Fock{o,v,g+l.ovov,g+l.fov,t,p.scratch});
  B.batch('N','N',o,v,v,1.,t,p.pairs,0.,p.ooov,oo,0,vv);
  B.map(l.x*oo,Hole{o,v,g+l.ovoo,p.scratch,p.ooov});
  B.batch('T','N',v,vv,o,-1.,t,p.pairs,0.,p.ovvv,o,0,o*vv);
  B.map(l.x*vv,Particle{v,g+l.ovvv,p.ovvv});

  // B'_{mj}=B_{mj}+t_j^b B_{mb}, B'_{bf}=B_{bf}-t_m^b B_{mf},
  // B'_{ai}=B_{ia}+t_i^b B_{ba}-t_m^a B'_{mi}. Auxiliary index last.
  double *hh=p.scratch,*pp=hh+oo*q,*hp=pp+vv*q,*tmp=hp+x*q;
  B.batch('N','N',o,q,v,1.,t,g+l.ov,0.,hh,o,0,v*q);
  B.map(oo*q,Add{g+l.oo,hh});
  B.gemm('T','N',v,v*q,o,-1.,t,g+l.ov,0.,pp);
  B.map(vv*q,Add{g+l.vv,pp});
  B.gemm('N','N',o,v*q,v,1.,t,g+l.vv,0.,hp);
  B.map(x*q,Add{g+l.ov,hp});
  B.gemm('T','N',v,o*q,o,1.,t,hh,0.,tmp);
  B.map(x*q,SubtractTranspose{o,v,q,tmp,hp});
  B.gemm('N','T',x,vv,q,1.,hp,pp,0.,p.vvvo);  // [ia,bf] = (ai|bf)
  B.map(oo*q,TransposeOO{o,q,hh});
  B.gemm('N','T',x,oo,q,1.,hp,hh,0.,p.ovoo); // [ia,jm] = (ai|mj)
}

// The folded right CC3 Jacobian uses two sets of factors. The derivative
// of the numerator enters R3(omega), while the derivative of the feedback
// integrals acts on unshifted ground T3. See Paul et al., Eq. (23).
template<class Backend>
void response(Backend& B,const Layout& l,const double* g,const double* t,const double* u,
              Panels p,Panels d) {
  const int o=l.o,v=l.v,q=l.q,x=l.x,oo=o*o,vv=v*v;
  dress(B,l,g,t,p);
  B.map(x,Fock{o,v,g+l.ovov,nullptr,u,d.scratch});
  B.batch('N','N',o,v,v,1.,u,p.pairs,0.,d.ooov,oo,0,vv);
  B.map(l.x*oo,Hole{o,v,nullptr,d.scratch,d.ooov});
  B.batch('T','N',v,vv,o,-1.,u,p.pairs,0.,d.ovvv,o,0,o*vv);

  // dress left the transformed three-center factors in p.scratch.
  double *hh=p.scratch,*pp=hh+oo*q,*hp=pp+vv*q;
  double *dhh=d.scratch,*dpp=dhh+oo*q,*dhp=dpp+vv*q,*tmp=dhp+x*q;
  B.batch('N','N',o,q,v,1.,u,g+l.ov,0.,dhh,o,0,v*q);
  B.gemm('T','N',v,v*q,o,-1.,u,g+l.ov,0.,dpp);
  B.gemm('N','N',o,v*q,v,1.,u,g+l.vv,0.,dhp);
  B.map(oo*q,TransposeOO{o,q,hh});
  B.gemm('T','N',v,o*q,o,1.,u,hh,0.,tmp);
  B.gemm('T','N',v,o*q,o,1.,t,dhh,1.,tmp);
  B.map(x*q,SubtractTranspose{o,v,q,tmp,dhp});
  B.map(oo*q,TransposeOO{o,q,hh});
  B.map(oo*q,TransposeOO{o,q,dhh});
  B.gemm('N','T',x,vv,q,1.,dhp,pp,0.,d.vvvo);
  B.gemm('N','T',x,vv,q,1.,hp,dpp,1.,d.vvvo);
  B.gemm('N','T',x,oo,q,1.,dhp,hh,0.,d.ovoo);
  B.gemm('N','T',x,oo,q,1.,hp,dhh,1.,d.ovoo);
}

} } }
#undef CC3_HD
