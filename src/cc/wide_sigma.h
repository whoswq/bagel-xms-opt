// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/eom_sigma.h>
#include <src/cc/wide_residual.h>
#include <src/cc/wide_integrals.h>

namespace bagel { namespace cc { namespace wide {
namespace sigma_detail {

// No ovvv block is stored in this layout.
struct Blocks : Data {
  size_t x=o*v;
};

// Each lower-triangular Davidson coefficient represents a normalized
// symmetric pair (ia,jb). Traverse whole rows instead of decoding each
// index with a square root. A virtual tile keeps both stores local.
enum class PairForm { doubles, tau, exchange };

template<PairForm form>
void unpack(const Data& d,const double* r,double* out,const double* t1=nullptr) {
  constexpr size_t edge=32;
  constexpr bool exchange=form==PairForm::exchange;
  const size_t o=d.o,v=d.v,x=o*v,blocks=(v+edge-1)/edge;
  const size_t ld=exchange ? x : v;
  #pragma omp parallel for schedule(dynamic) if(x*x>=65536)
  for (size_t block=0;block<o*blocks;++block) {
    const size_t i=block/blocks,a0=block%blocks*edge,stop=std::min(a0+edge,v);
    for (size_t j=0;j<=i;++j) {
      // R[ijab] supplies X[ja,ib] and X[ib,ja].
      double* ij=out+(exchange ? (j*x+i)*v : (i*o+j)*v*v);
      double* ji=out+(exchange ? (i*x+j)*v : (j*o+i)*v*v);
      const size_t limit=i==j ? stop : v;
      for (size_t b0=0;b0<limit;b0+=edge) {
        for (size_t a=a0;a<stop;++a) {
          const size_t ia=i*v+a,end=std::min(b0+edge,i==j ? a+1 : v);
          const double* row=r+x+residual_detail::triangle(ia)+j*v;
          for (size_t b=b0;b<end;++b) {
            const size_t jb=j*v+b;
            const double z=row[b]*(ia==jb ? 1. : 0.7071067811865475244);
            if constexpr (form==PairForm::tau) {
              ij[a*v+b]=z+r[ia]*t1[jb]+t1[ia]*r[jb];
              ji[b*v+a]=z+r[jb]*t1[ia]+t1[jb]*r[ia];
            } else {
              ij[a*ld+b]=z;
              ji[b*ld+a]=z;
            }
          }
        }
      }
    }
  }
}

// The two half transforms [ia,Q] fit in the dead ladder tail. Their
// product can also borrow the expired DF stripe. Compare with just the
// channel GEMMs, before the cost of building the ordinary ladder.
inline bool seed_df(const Data& d) {
  const size_t o=d.o,v=d.v,q=d.q,x=o*v;
  const eom_detail::Compact layout{o,v};
  const size_t tail=layout.words-layout.dot_q;
  const double h=residual_detail::triangle(o),p=residual_detail::triangle(v);
  return d.vv && q && q<=std::numeric_limits<int>::max()/v &&
         2*x*q<=tail && (x*x<=tail-2*x*q || x*x<=residual_extra(d)) &&
         2.*q*x*(x+2*v)<4.*h*p*p;
}

struct Backend : residual_detail::Backend {
  std::unique_ptr<double[]> panel;
  double* trace;

  Backend(Engine& e,const Data& data,double* work,double* stripe)
    : residual_detail::Backend{e,data,nullptr,stripe},
      trace(work+eom_detail::Compact{data.o,data.v}.trace) {
    if (!stripe) {
      panel.reset(new double[residual_extra(d)]);
      buffer=panel.get();
    }
  }

  void ladder(double* dst,double* dot_tau) {
    // The accumulated half-residual precedes dot_tau. All slots after
    // dot_tau and the entire doubles image are dead at this point.
    scratch=dot_tau;
    residual_detail::Backend::ladder(dst,dot_tau);
  }

  void unpack_tau(const double* r,const double* t1,double* dst) {
    unpack<PairForm::tau>(d,r,dst,t1);
  }
  void pair_product(const double* singles,double* out) {
    oovv_product(engine,d,singles,out,buffer);
  }
  void pair_sum(double* out,const double* product,const double* q) {
    build_b(d,out,product,q);
  }
  void unpack_x(const double* r,double* dst) {
    unpack<PairForm::exchange>(d,r,dst);
  }
  void unpack_r2(const double* r,double* dst) {
    unpack<PairForm::doubles>(d,r,dst);
  }

  // X[ja,ib] = R[ijab]. Combine contiguous rows in place without a
  // second traversal of the packed vector. For i=j, U equals X.
  void couple_x(double* x) {
    const size_t o=d.o,v=d.v,n=o*v;
    // The number of partner rows grows with i. Distribute consecutive
    // strips cyclically so early threads do not finish much sooner.
    #pragma omp parallel for schedule(static,32) if(n*n>=65536)
    for (size_t ia=0;ia<n;++ia) {
      const size_t i=ia/v,a=ia%v;
      for (size_t j=0;j<i;++j) {
        double* left=x+ia*n+j*v;
        double* right=x+(j*v+a)*n+i*v;
        #pragma omp simd
        for (size_t b=0;b<v;++b) {
          const double l=left[b],r=right[b];
          left[b]=2.*r-l;
          right[b]=2.*l-r;
        }
      }
    }
  }

  // R2=0 gives d(tau) = R1*T1 + T1*R1. The symmetric vv factors
  // [ca,Q] let each half transform use one contiguous GEMM. No packed
  // ladder state is needed by later operations in the compact schedule.
  bool seed_ladder(const double* t1,const double* r1,double* dot_tau,double* dst) {
    if (!seed_df(d)) return false;
    const size_t o=d.o,v=d.v,q=d.q,x=o*v;
    double* fr=dot_tau+x*x;
    double* ft=fr+x*q;
    const eom_detail::Compact layout{o,v};
    double* y=x*x<=layout.words-layout.dot_q-2*x*q ? ft+x*q : buffer;
    gemm('N','N',o,v*q,v,1.,r1,d.vv,0.,fr);
    gemm('N','N',o,v*q,v,1.,t1,d.vv,0.,ft);
    gemm('N','T',x,x,q,1.,fr,ft,0.,y);
    // Convert Y[ia,jb] + Y[jb,ia] into the ijab amplitude layout.
    constexpr size_t edge=32;
    #pragma omp parallel for schedule(dynamic) if(x*x>=65536)
    for (size_t i=0;i<o;++i) {
      for (size_t j=0;j<=i;++j) {
        const double* ij=y+(i*x+j)*v;
        const double* ji=y+(j*x+i)*v;
        double* aij=dst+(i*o+j)*v*v;
        double* aji=dst+(j*o+i)*v*v;
        for (size_t a0=0;a0<v;a0+=edge) for (size_t b0=0;b0<v;b0+=edge) {
          for (size_t a=a0;a<std::min(a0+edge,v);++a) {
            for (size_t b=b0;b<std::min(b0+edge,v);++b) {
              const double z=ij[a*x+b]+ji[b*x+a];
              aij[a*v+b]=z;
              if (i!=j) aji[b*v+a]=z;
            }
          }
        }
      }
    }
    return true;
  }

  // Overwrite a particle-hole interaction by its product with X or U.
  // The old rows are independent and an expired o^3 v slot can hold o^2
  // output rows. The unused DF stripe can be wider for small o.
  // No GEMM reads from an array it is writing.
  void right_product(double* a,const double* b,double* rows) {
    const size_t n=d.o*d.v,stripe=residual_extra(d)/n;
    const size_t step=std::max(d.o*d.o,stripe);
    if (stripe>d.o*d.o) rows=buffer;
    for (size_t start=0;start<n;start+=step) {
      const size_t count=std::min(step,n-start);
      double* out=a+start*n;
      gemm('N','N',count,n,n,1.,out,b,0.,rows);
      #pragma omp parallel for schedule(static) if(count*n>=65536)
      for (size_t i=0;i<count;++i) std::copy_n(rows+i*n,n,out+i*n);
    }
  }

  // F(T1) = Tr(2Q-P) is already available in the Lvv construction.
  void save_trace(const double* lvv,const double* fvv) {
    for (size_t i=0;i<d.v*d.v;++i) trace[i]=lvv[i]-fvv[i];
  }

  // The singles contribution from ovvv is the spin trace of Z minus
  // T1 F(T1)^T. Its derivative subtracts both product-rule terms.
  void remove_disconnected(const double* t1,const double* r1,const double* df,double* sigma) {
    gemm('N','T',d.o,d.v,d.v,-1.,r1,trace,1.,sigma);
    gemm('N','T',d.o,d.v,d.v,-1.,t1,df,1.,sigma);
  }
};

} // namespace sigma_detail

inline size_t wide_sigma_size(size_t o,size_t v) {
  if (sizeof(size_t)<8 || !o || !v || o>1289 || v>46340)
    throw std::length_error("Unsupported wide EOM-CCSD dimensions");
  return eom_detail::Compact{o,v}.words;
}

// These trailing words need not be preserved between Jacobian actions.
inline size_t wide_sigma_tail(size_t o,size_t v) {
  return wide_sigma_size(o,v)-eom_detail::Compact{o,v}.dot_s;
}

// Keep work live across all calls. An optional reusable stripe of
// residual_extra(d) doubles avoids repeated allocation of the DF panel.
inline void wide_prepare(Engine& e,const Data& d,const double* t,double* work,
                         double* diag=nullptr,double* stripe=nullptr) {
  sigma_detail::Backend backend(e,d,work,stripe);
  eom_detail::compact_prepare(backend,sigma_detail::Blocks{d},t,work,diag);
}

// Packed r uses the normalized lower triangle after the singles. For a
// pure CIS seed the caller may pass only the o*v singles in either mode.
inline void wide_sigma(Engine& e,const Data& d,const double* t,const double* r,
                       double* s,double* work,double* stripe=nullptr,bool singles_only=false,bool packed=false) {
  sigma_detail::Backend backend(e,d,work,stripe);
  eom_detail::compact_sigma(backend,sigma_detail::Blocks{d},t,r,s,work,singles_only,packed);
}

} } }
