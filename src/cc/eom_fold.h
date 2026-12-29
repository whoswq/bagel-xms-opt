// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cstddef>
#include <src/cc/paired.h>

#ifdef __CUDACC__
#define EOM_FOLD_HD __host__ __device__
#else
#define EOM_FOLD_HD
#endif

namespace bagel { namespace cc {

// Persistent W[d,j,a,b], M[i,j,a,l]. Build in dead directional storage.
inline std::size_t eom_fold_size(std::size_t o,std::size_t v) {
  return o*v*(o*o+v*v);
}

namespace fold_detail {
using std::size_t;

// A CIS seed has R2=0. Its particle ladder is Y + Y^T in (ai,bj)
// indices, Y = F(R1) F(T1)^T and F(T1)[ai,Q] = T1[ic] (ac|Q).
// Reuse the three still unused doubles slots following dot_tau when
// the two half transforms and the product fit and cost fewer FLOPs.
inline bool seed_df(const Layout& l) {
  return l.q<=l.x && 2.*l.q*l.x*(l.x+2*l.v)<4.*l.I*l.P*l.P;
}

struct SeedScatter {
  int o,v;
  const double* y;
  double* r;
  EOM_FOLD_HD void operator()(size_t pos) const {
    const int n=int(pos),b=n%v,a=n/v%v,j=n/(v*v)%o,i=n/(o*v*v);
    const int ai=a*o+i,bj=b*o+j;
    r[pos]=y[ai*(o*v)+bj]+y[bj*(o*v)+ai];
  }
};

template<class Backend>
void seed_ladder(Backend& B,const Layout& l,const double* vv,const double* t1,const double* r1,
                 double* dtau,double* out) {
  const size_t o=l.o,v=l.v,q=l.q,x=l.x;
  double *fr=dtau+x*x,*ft=fr+x*q,*y=ft+x*q;
  B.batch('N','N',o,q,v,1.,r1,vv,0.,fr,v,0,v*q);
  B.batch('N','N',o,q,v,1.,t1,vv,0.,ft,v,0,v*q);
  B.gemm('N','T',x,x,q,1.,fr,ft,0.,y);
  B.map(x*x,SeedScatter{int(o),int(v),y,out});
  if (paired::enabled(o,v)) {
    // Paired Z still expects the current packed direction in ladder scratch.
    double* dest=B.work+(B.plan.cached ? 2*l.P*l.P : 0);
    B.map(l.I*l.P,PackTau{int(o),int(v),int(l.P),l.I*l.P,dtau,dest});
  }
}

// The particle-hole derivatives before the T2 terms are
//   dA[ia,kc] = R[id] C[kc,ad] - R[la] D[kc,li]
//   dB[ia,kc] = R[id] C[kd,ac] - R[la] D[lc,ki]
// C[kc,ad]=(kc|ad) - T[la](kc|ld). Apply the fixed factors U and X
// to these two coefficients once, before multiplying by each R1.
// S += dA + (dA-dB/2)U - (dB X)/2 - exchange_ab(dB X).
struct PackD {
  int o,v;
  const double* d;
  double *direct,*exchange;
  EOM_FOLD_HD void operator()(size_t pos) const {
    const int n=int(pos),li=n/(o*v),kc=n%(o*v);
    const int l=li/o,i=li%o,k=kc/v,c=kc%v;
    const double y=d[((l*v+c)*o+k)*o+i];
    direct[pos]=.5*y-d[kc*o*o+li];
    exchange[pos]=y;
  }
};

struct Occupied {
  int o,v;
  const double *d,*z,*du,*dx;
  double* m;
  EOM_FOLD_HD void operator()(size_t pos) const {
    // M[ij,a,l] multiplies R[lb]. The term multiplying R[la] can
    // interchange ij and ab under the final (1+Pij Pab) projection.
    const int n=int(pos),l=n%o,a=n/o%v,j=n/(o*v)%o,i=n/(o*o*v);
    const int x=o*v,ia=i*v+a,ja=j*v+a,li=l*o+i,lj=l*o+j;
    m[pos]=dx[li*x+ja]-z[pos]+du[lj*x+ia]+.5*dx[lj*x+ia]-d[ia*o*o+lj];
  }
};

// A block of virtual labels d in the minor pair (d,a). Form both
// singles dressings of C with one two-member strided batch.
struct PackV {
  int o,v,start,width;
  size_t span;
  const double* eri;
  double* panel;
  EOM_FOLD_HD void operator()(size_t pos) const {
    const int n=int(pos),l=n%o,d=start+n/o%width,kc=n/(o*width),k=kc/v,c=kc%v;
    panel[pos]=eri[(kc*o+l)*v+d];
    panel[span+pos]=eri[((k*v+d)*o+l)*v+c];
  }
};

struct DressV {
  int v,start,width;
  size_t span;
  const double* ovvv;
  double *dressed,*out;
  EOM_FOLD_HD void operator()(size_t pos) const {
    const int n=int(pos),a=n%v,d=start+n/v%width,kc=n/(width*v),k=kc/v,c=kc%v;
    const double direct=ovvv[(kc*v+d)*v+a]-dressed[pos];
    const double exchange=ovvv[((k*v+d)*v+c)*v+a]-dressed[span+pos];
    dressed[pos]=direct;
    out[pos]=direct-.5*exchange;
    out[span+pos]=exchange;
  }
};

struct Virtual {
  int o,v,width;
  const double *direct,*cu,*cx;
  double* w;
  EOM_FOLD_HD void operator()(size_t pos) const {
    const int n=int(pos),b=n%v,a=n/v%v,j=n/(v*v)%o,d=n/(o*v*v);
    const int ab=((d*v+a)*o+j)*v+b,ba=((d*v+b)*o+j)*v+a;
    w[pos]=direct[((j*v+b)*width+d)*v+a]+cu[ab]-.5*cx[ab]-cx[ba];
  }
};

template<class Backend>
void prepare(Backend& B,size_t o,size_t v,const double* t1,const double* d,const double* z,
             const double* u,const double* x,const double* ovov,const double* ovvv,
             double* fold,double* work) {
  const size_t ov=o*v,oo=o*o,span=oo*ov;
  double* m=fold+ov*v*v;
  double *left=work,*right=left+span,*du=right+span;
  B.map(span,PackD{int(o),int(v),d,left,right});
  B.gemm('N','N',oo,ov,ov,1.,left,u,0.,du);
  B.gemm('N','N',oo,ov,ov,1.,right,x,0.,left);
  B.map(span,Occupied{int(o),int(v),d,z,du,left,m});

  // At most 2 o^3 v + 4 o^2 v^2 doubles, borrowed from the same
  // directional tail as the wide ladder. Balance the final two blocks.
  const size_t groups=(v+o-1)/o,step=(v+groups-1)/groups;
  for (size_t start=0;start<v;start+=step) {
    const size_t w=std::min(step,v-start),rows=ov*w,packed=rows*o,block=rows*v;
    double *dressed=work+2*packed,*factors=dressed+2*block;
    B.map(packed,PackV{int(o),int(v),int(start),int(w),packed,ovov,work});
    B.batch('N','N',rows,v,o,1.,work,t1,0.,dressed,2,packed,0);
    B.map(block,DressV{int(v),int(start),int(w),block,ovvv,dressed,factors});
    double *cu=dressed+block,*cx=factors;
    B.gemm('T','N',w*v,ov,ov,1.,factors,u,0.,cu);
    B.gemm('T','N',w*v,ov,ov,1.,factors+block,x,0.,cx);
    B.map(block,Virtual{int(o),int(v),int(w),dressed,cu,cx,fold+start*ov*v});
  }
}

template<class Backend>
void apply(Backend& B,size_t o,size_t v,const double* r1,const double* fold,double* s) {
  B.gemm('N','N',o,o*v*v,v,1.,r1,fold,1.,s);
  B.gemm('N','N',o*o*v,v,o,1.,fold+o*v*v*v,r1,1.,s);
}

} // namespace fold_detail
} }
#undef EOM_FOLD_HD
