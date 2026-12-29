// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/wide_integrals.h>
#include <src/cc/wide_residual.h>

namespace bagel { namespace cc { namespace wide {
namespace compact_detail {

struct Layout {
  size_t o,v;
  size_t x=o*v,n=x*x,oo=o*o;
  // Each temporary can hold an ooov intermediate or at least a full
  // occupied strip of a particle-hole matrix, whichever is larger.
  size_t panel=x*std::max(oo,v);
  // The dressed hole must survive the packed particle ladder. After
  // tau the latter borrows four triangular arrays in the same arena.
  size_t hole=std::max(oo*oo,o*(o+1)*v*(v+1)-n);
  size_t words=2*n+std::max({2*panel+v*v+x+oo,oo*oo+oo*x,hole+oo*oo});
};

using Backend=residual_detail::Backend;

// Transpose a square matrix into another slot in cache-sized tiles.
inline void transpose(size_t x,const double* from,double* to) {
  constexpr size_t edge=32;
  #pragma omp parallel for schedule(static) if(x*x>=65536)
  for (size_t i0=0;i0<x;i0+=edge) {
    for (size_t j0=0;j0<x;j0+=edge)
      for (size_t i=i0;i<std::min(i0+edge,x);++i)
        for (size_t j=j0;j<std::min(j0+edge,x);++j)
          to[i*x+j]=from[j*x+i];
  }
}

// Initially p and q hold the mixed products. Finish B before A so D
// can be transposed in place. On return b=B, p=A and q is dead.
inline void interactions(Backend& B,const double* t1,double* d,double* p,double* q,double* b) {
  const Data& g=B.d;
  const size_t o=g.o,v=g.v,x=o*v;
  B.gemm('N','T',o*x,o,v,1.,g.ovov,t1,0.,d);
  B.map(o*x,ccsd_detail::Map9<false,size_t>{o,v,d,g.ovoo});
  B.gemm('T','N',o*x,v,o,-1.,d,t1,0.,b);
  // B[iakc] = -(D*T1)[ckia] + Q[kiac] + (ki|ac).
  constexpr size_t edge=32;
  #pragma omp parallel for schedule(static) if(x*x>=65536)
  for (size_t ia0=0;ia0<o*x;ia0+=edge) {
    for (size_t c0=0;c0<v;c0+=edge) {
      for (size_t row=ia0;row<std::min(ia0+edge,o*x);++row) {
        const size_t k=row/x,i=(row/v)%o,a=row%v;
        for (size_t c=c0;c<std::min(c0+edge,v);++c)
          q[row*v+c]=b[c*o*x+row]+q[row*v+c]+oovv_value(g,k,i,a,c);
      }
    }
  }
  #pragma omp parallel for schedule(static) if(x*x>=65536)
  for (size_t ia=0;ia<x;++ia)
    for (size_t k=0;k<o;++k)
      std::copy_n(q+(k*x+ia)*v,v,b+ia*x+k*v);
  #pragma omp parallel for schedule(static) if(o*o*x>=65536)
  for (size_t kc=0;kc<x;++kc)
    for (size_t l=0;l<o;++l)
      for (size_t i=0;i<l;++i)
        std::swap(d[(kc*o+l)*o+i],d[(kc*o+i)*o+l]);
  B.gemm('N','N',o*x,v,o,-1.,d,t1,0.,q);
  // A[iakc] = -(D*T1)[kcia] + P[kcai].
  #pragma omp parallel for schedule(static) if(x*x>=65536)
  for (size_t kc=0;kc<x;++kc)
    for (size_t i=0;i<o;++i)
      for (size_t a=0;a<v;++a)
        q[kc*x+i*v+a]+=p[kc*x+a*o+i];
  transpose(x,q,p);
}

// Form only the requested rows of X,E or U,spin. Simultaneous pair
// symmetry gives contiguous virtual reads even in the exchange terms.
template<bool Spin>
void pack(const Data& d,const double* t2,size_t start,size_t rows,double* t,double* g) {
  const size_t o=d.o,v=d.v,x=o*v;
  #pragma omp parallel for schedule(static) if(rows*x>=65536)
  for (size_t row=0;row<rows;++row) {
    const size_t ia=start+row,i=ia/v,a=ia%v;
    for (size_t j=0;j<o;++j) {
      const size_t pos=row*x+j*v;
      if (t) {
        const double* ex=t2+((j*o+i)*v+a)*v;
        if constexpr (Spin) {
          const double* direct=t2+((i*o+j)*v+a)*v;
          for (size_t b=0;b<v;++b) t[pos+b]=2.*direct[b]-ex[b];
        } else std::copy_n(ex,v,t+pos);
      }
      if (g) {
        const double* ex=d.ovov+((j*v+a)*o+i)*v;
        const double* direct=d.ovov+ia*x+j*v;
        for (size_t b=0;b<v;++b)
          g[pos+b]=Spin ? .5*direct[b]-.25*ex[b] : -.5*ex[b];
      }
    }
  }
}

// Four (ov)^3 products, as in the full residual. Use the dead ooov
// slots and, if wider, the expired DF panel for the two operands.
inline void products(Backend& B,const Layout& l,const double* t1,const double* t2,
                     double* a,double* b,double* s,double* f,double* tmp) {
  const size_t o=l.o,v=l.v,x=l.x,extra=residual_extra(B.d);
  // A large DF stripe can hold both operands. Otherwise put one in
  // each arena or, for a very narrow stripe, both in the ooov slots.
  const size_t span=std::max({l.panel,std::min(2*l.panel,extra),extra/2});
  const size_t width=std::min(o,span/(x*v))*v;
  double* const rows=extra>=l.panel ? B.buffer : tmp+l.panel;
  double* const tile=extra/2>2*l.panel ? B.buffer+span : tmp;
  // B += X E. X is symmetric in the compound index.
  for (size_t k=0;k<x;k+=width) {
    const size_t w=std::min(width,x-k);
    pack<false>(B.d,t2,k,w,rows,tile);
    B.gemm('T','N',x,x,w,1.,rows,tile,1.,b);
  }
  // Walk back through j strips to reuse the last X panel. The two
  // virtual orders of BX are both available within the same strip.
  for (size_t end=x;end;) {
    const size_t start=(end-1)/width*width,w=end-start;
    if (end!=x) pack<false>(B.d,t2,start,w,rows,nullptr);
    B.gemm('N','T',x,w,x,1.,b,rows,0.,tile);
    #pragma omp parallel for schedule(static) if(w*x>=65536)
    for (size_t ia=0;ia<x;++ia) {
      const size_t i=ia/v,a0=ia%v;
      for (size_t j=0;j<w;j+=v) {
        double* out=s+(i*x+start+j+a0)*v;
        for (size_t c=0;c<v;++c)
          out[c]=out[c]-.5*tile[ia*w+j+c]-tile[(i*v+c)*w+j+a0];
      }
    }
    end=start;
  }
  // The old B slot now holds U until all singles terms are complete.
  double* const u=b;
  pack<true>(B.d,t2,0,x,u,nullptr);
  const size_t step=std::min(o,std::max(2*l.panel,extra)/(x*v))*v;
  double* const panel=extra>2*l.panel ? B.buffer : tmp;
  for (size_t k=0;k<x;k+=step) {
    const size_t w=std::min(step,x-k);
    pack<true>(B.d,t2,k,w,nullptr,panel);
    B.engine.gemm('N','T',x,w,x,1.,u,panel,1.,a+k,x,x,x);
    B.gemm('N','N',w,1,x,4.,panel,t1,0.,f+k);
  }
  for (size_t i=0;i<x;i+=step) {
    const size_t w=std::min(step,x-i);
    B.gemm('N','N',w,x,x,1.,a+i*x,u,0.,panel);
    B.map(w*o,ccsd_detail::Map20<false,size_t>{o,v,s+i*x,panel});
  }
}

} // namespace compact_detail

inline size_t compact_size(size_t o,size_t v) {
  if (sizeof(size_t)<8 || !o || !v || o>1289 || v>46340)
    throw std::length_error("Unsupported compact CCSD dimensions");
  return compact_detail::Layout{o,v}.words;
}

// Same Jacobi numerator and DF panel budget as residual_wide. Keep
// the half-residual S in the output until both ladders are finished.
inline void residual_compact(Engine& engine,const Data& d,const double* t,double* r,double* scratch) {
  using namespace ccsd_detail;
  const size_t o=d.o,v=d.v,x=o*v;
  const compact_detail::Layout l{o,v};
  std::unique_ptr<double[]> panel(new double[residual_extra(d)]);
  residual_detail::Backend B{engine,d,scratch,panel.get()};
  const double *t1=t,*t2=t+x;
  double *s=r+x,*tau=scratch,*p=scratch+l.n,*tmp=p+l.n,*z=tmp+l.panel;
  double *lvv=z+l.panel,*loo=lvv+v*v,*f=loo+o*o;
  B.map(o*x,Map1<false,size_t>{o,v,tau,t2,t1});
  oovv_product(engine,d,t1,tmp,B.buffer);
  B.map(o,Map5<false,size_t>{o,v,r,d.fov,tmp});
  B.mixed(t1,tau,z,p,s,r);
  B.map(o*o*o,Map6<false,size_t>{o,v,z,tmp});
  B.map(o*x,Map7<false,size_t>{o,v,tmp,z});
  B.map(v,Map8<false,size_t>{o,v,lvv,d.fvv,s,p});

  // tau -> B -> U, p -> A, q -> S.
  compact_detail::interactions(B,t1,z,p,s,tau);
  B.gemm('N','N',o*x,v,o,-1.,tmp,t1,0.,s);
  B.map(o*x,Map12<false,size_t>{o,v,s,p});
  B.map(o*x,Map14<false,size_t>{o,v,p,d.ovov,tau});
  compact_detail::products(B,l,t1,t2,p,tau,s,f,tmp);

  const double* u=tau;
  B.map(o,Map21<false,size_t>{o,v,f,d.fov});
  B.gemm('T','N',v,v,o*x,-1.,u,d.ovov,1.,lvv);
  B.gemm('T','N',v,v,o,-1.,t1,f,1.,lvv);
  B.gemm('N','T',o,o,x*v,1.,d.ovov,u,0.,loo);
  B.map(o,Map22<false,size_t>{o,v,loo,d.foo});
  B.gemm('T','N',o*o,1,x,2.,d.ovoo,t1,1.,loo);
  B.map(o*o*o,Map23<false,size_t>{o,v,tmp,d.ovoo});
  B.gemm('N','N',o*o,1,x,-1.,tmp,t1,1.,loo);
  B.gemm('N','N',x,1,x,2.,d.ovov,t1,1.,r);
  B.gemm('N','N',x,1,x,1.,u,f,1.,r);
  B.gemm('T','N',o,v,o*x,-1.,d.ovoo,u,1.,r);
  B.gemm('N','T',o,v,v,1.,t1,lvv,1.,r);
  B.gemm('T','N',o,v,o,-1.,loo,t1,1.,r);
  B.gemm('N','T',o,o,v,1.,f,t1,1.,loo);
  B.gemm('N','T',o*x,v,v,1.,t2,lvv,1.,s);
  B.gemm('T','N',o,x*v,o,-1.,loo,t2,1.,s);

  // The two full slots are free. Place the hole above all four
  // packed panels, then overwrite tau with the particle ladder.
  double *h=tmp,*pack1=h+o*o*o*o,*hole=tmp+l.hole;
  B.map(o*x,Map1<false,size_t>{o,v,tau,t2,t1});
  B.map(o*o*o,Map2<false,size_t>{o,v,pack1,d.ovoo});
  B.gemm('N','T',o*o*o,o,v,1.,pack1,t1,0.,h);
  B.map(o*x,Map3<false,size_t>{o,v,p,d.ovov});
  B.gemm('N','T',o*o,o*o,v*v,1.,p,tau,0.,hole);
  B.map(o*o*o,Map4<false,size_t>{o,v,hole,d.oooo,h});
  B.ladder(tau,tau);
  B.map(o*x,Map1<false,size_t>{o,v,p,t2,t1});
  B.gemm('T','N',o*o,v*v,o*o,1.,hole,p,1.,tau);
  B.map(o*x,Map25<false,size_t>{o,v,tau,d.ovov,s});
  #pragma omp parallel for schedule(static) if(l.n>=65536)
  for (size_t i=0;i<x;++i) std::copy_n(tau+i*x,x,s+i*x);
}

} } }
