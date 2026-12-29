// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/ccsd.h>
#include <src/cc/wide.h>
#include <memory>

namespace bagel { namespace cc { namespace wide {
namespace residual_detail {

inline size_t triangle(size_t n) { return n*(n+1)/2; }

inline size_t width(const Data& d) {
  if (!d.tile || !d.v || !d.o || !d.q) throw std::invalid_argument("Empty wide CCSD block");
  return std::min(d.tile, std::max(size_t(1), d.v/2));
}

struct Backend {
  static constexpr bool device=false;
  Engine& engine;
  const Data& d;
  double* scratch;
  double* buffer;

  void gemm(char a,char b,size_t m,size_t n,size_t k,double alpha,const double* x,const double* y,
            double beta,double* z) {
    engine.gemm(a,b,m,n,k,alpha,x,y,beta,z);
  }

  template<class Op> void map(size_t n,Op fn) {
    #pragma omp parallel for schedule(static) if(n>=2048)
    for (size_t i=0;i<n;++i) fn(i);
  }

  // Real orbitals. Traverse only a >= b and c >= d. For a tile of a,b
  // the Gram matrix is indexed (ac,bd). The symmetric and antisymmetric
  // channel matrices reuse a single panel immediately after each GEMM.
  void ladder(double* out,const double* tau) {
    if (engine.ladder(d,tau,out)) return;
    const size_t o=d.o, v=d.v, w=width(d);
    const size_t h=triangle(o), p=triangle(v), span=h*p;
    // Only tau is live in the generated arena here. Four h*p arrays
    // fit in the remaining four o^2 v^2 slots, including singleton spaces.
    double* const plus=scratch+o*o*v*v;
    double* const minus=plus+span;
    double* const yp=minus+span;
    double* const ym=yp+span;
    #pragma omp parallel for schedule(static) if(o>1)
    for (size_t i=0;i<o;++i) {
      for (size_t j=0;j<=i;++j) {
        const size_t ij=triangle(i)+j;
        const double* t=tau+(i*o+j)*v*v;
        for (size_t c=0;c<v;++c) {
          const size_t start=ij*p+triangle(c);
          for (size_t e=0;e<c;++e) {
            plus[start+e]=.5*(t[c*v+e]+t[e*v+c]);
            minus[start+e]=.5*(t[c*v+e]-t[e*v+c]);
          }
          plus[start+c]=.5*t[c*v+c];
          minus[start+c]=0.;
        }
      }
    }
    // Gamma(ab,ce) = (ac|be) +/- (ae|bc) is symmetric under the
    // interchange of the unordered pairs. Build only strips c <= max(a)
    // and apply each off-diagonal rectangle in both orientations. When
    // compacting even a single vvQ row cannot fit beside the Gram tile,
    // retain the full-column algorithm with its original tiled pair order.
    const size_t capacity=w*w*(v*v+p);
    const size_t pairs=std::min(w*w,capacity/(v*(v+d.q)));
    const bool symmetric=pairs>0 && v>1;
    const size_t step=symmetric ? std::max(size_t(1),pairs/v) : w;
    const bool delegated=engine.packed_ladder(plus,yp);
    for (size_t a0=0;!delegated && a0<v;a0+=step) {
      const size_t na=std::min(step,v-a0);
      const size_t limit=symmetric ? a0+na : v;
      const size_t cols=triangle(limit);
      // A complete a strip has consecutive ab indices. If it is too
      // wide, split a single a into consecutive b segments instead.
      const size_t width_b=symmetric ? std::min(w*w,capacity/(limit*(limit+d.q))) : w;
      for (size_t b0=0;b0<=a0;b0+=width_b) {
        const size_t nb=std::min(width_b,limit-b0);
        const bool diagonal=a0==b0;
        const size_t rows=symmetric ? (na==1 ? nb : cols-triangle(a0))
                                    : (diagonal ? triangle(na) : na*nb);
        const size_t first=triangle(a0)+(symmetric ? b0 : na*b0);
        double* const channel=buffer+na*nb*limit*limit;
        const double* left=d.vv+a0*v*d.q;
        const double* right=d.vv+b0*v*d.q;
        if (limit<v) {
          // Alias the future channel panel while gathering the prefix.
          // For multiple a, the left rows are a subset of the right.
          #pragma omp parallel for schedule(static) if(nb*limit*d.q>=65536)
          for (size_t b=0;b<nb;++b)
            std::copy_n(right+b*v*d.q,limit*d.q,channel+b*limit*d.q);
          right=channel;
          if (na>1) left=channel+a0*limit*d.q;
        }
        gemm('N','T',na*limit,nb*limit,d.q,1.,left,right,0.,buffer);
        for (int sign : {1,-1}) {
          #pragma omp parallel for collapse(2) schedule(static) if(rows*limit>=2048)
          for (size_t a=0;a<na;++a) {
            for (size_t b=0;b<nb;++b) {
              if (b0+b>a0+a) continue;
              const double* block=buffer+(a*limit*nb+b)*limit;
              const size_t index=symmetric ? triangle(a0+a)+b0+b-first
                                           : (diagonal ? triangle(a) : a*nb)+b;
              double* row=channel+index*cols;
              // Block the transposed read to reuse cache lines before
              // advancing to a different page of (ac|bd).
              constexpr size_t edge=32;
              for (size_t c0=0;c0<limit;c0+=edge) {
                for (size_t e0=0;e0<=c0;e0+=edge) {
                  const size_t end=std::min(limit,c0+edge);
                  for (size_t c=c0;c<end;++c) {
                    const size_t start=triangle(c), stop=std::min(c+1,e0+edge);
                    #pragma omp simd
                    for (size_t e=e0;e<stop;++e)
                      row[start+e]=block[c*nb*limit+e]+sign*block[e*nb*limit+c];
                  }
                }
              }
            }
          }
          const double* x=sign>0 ? plus : minus;
          double* y=sign>0 ? yp : ym;
          engine.gemm('N','T',h,rows,cols,1.,x,channel,0.,y+first,p,cols,p);
          if (symmetric && a0)
            engine.gemm('N','N',h,triangle(a0),rows,1.,x+first,channel,1.,y,p,cols,p);
        }
      }
    }
    const size_t order=(delegated || symmetric) ? v : w;
    #pragma omp parallel for schedule(static) if(o>1)
    for (size_t i=0;i<o;++i) {
      for (size_t j=0;j<=i;++j) {
        size_t pos=(triangle(i)+j)*p;
        double* r=out+(i*o+j)*v*v;
        double* s=out+(j*o+i)*v*v;
        for (size_t a0=0;a0<v;a0+=order) {
          const size_t na=std::min(order,v-a0);
          for (size_t b0=0;b0<=a0;b0+=order) {
            for (size_t a=a0;a<a0+na;++a) {
              const size_t end=std::min(b0+order,a+1);
              for (size_t b=b0;b<end;++b,++pos) {
                const double x=yp[pos], y=i==j ? 0. : ym[pos];
                r[a*v+b]=x+y;
                r[b*v+a]=x-y;
                if (i!=j) {
                  s[b*v+a]=x+y;
                  s[a*v+b]=x-y;
                }
              }
            }
          }
        }
      }
    }
  }

  // (kd|ca) for one occupied k and a stripe of d. Read the regenerated
  // panel in three matrix views before reusing its storage. P and Q never
  // require transposing a three-virtual integral.
  void mixed_products(const double* t1,const double* tau,double* z,double* p,double* q,double* r1=nullptr) {
    const size_t o=d.o, v=d.v, tile=width(d);
    // Occupied stripes share the entire ladder buffer. A wider d panel
    // reduces the number of re-reads of the vv factors and tau.
    const size_t capacity=tile*tile*(v*v+triangle(v));
    const size_t w=std::min(std::max(size_t(1),v-1),capacity/(v*v));
    if (!engine.mixed(d,t1,tau,z,p,q)) for (size_t k=0;k<o;++k) {
      for (size_t start=0;start<v;start+=w) {
        const size_t n=std::min(w,v-start);
        gemm('N','T',n,v*v,d.q,1.,d.ov+(k*v+start)*d.q,d.vv,0.,buffer);
        engine.gemm('N','N',o*o,v,n*v,1.,tau+start*v,buffer,start ? 1. : 0.,
                    z+k*o*o*v,v*v,v,v);
        gemm('N','T',n*v,o,v,1.,buffer,t1,0.,p+(k*v+start)*v*o);
        engine.gemm('N','N',o,v*v,n,1.,t1+start,buffer,start ? 1. : 0.,
                    q+k*o*v*v,v,v*v,v*v);
      }
    }
    if (!r1) return;
    // Z[k,j,i,a] = sum_dc tau[j,i,d,c] (kd|ca). Its spin trace
    // gives the fourth ovvv product after removing the disconnected
    // t1*t1 part. P and Q supply precisely this correction.
    #pragma omp parallel for schedule(static) if(o*v>=2048)
    for (size_t i=0;i<o;++i) {
      for (size_t k=0;k<o;++k) {
        const double* x=z+((k*o+k)*o+i)*v;
        const double* y=z+((k*o+i)*o+k)*v;
        for (size_t a=0;a<v;++a) r1[i*v+a]+=2.*x[a]-y[a];
      }
    }
  }

  void mixed(const double* t1,const double* tau,double* z,double* p,double* q,double* r1) {
    mixed_products(t1,tau,z,p,q,r1);
    const size_t o=d.o, v=d.v;
    #pragma omp parallel for schedule(static) if(v*v>=2048)
    for (size_t a=0;a<v;++a) {
      for (size_t c=0;c<v;++c) {
        double f=0.;
        for (size_t k=0;k<o;++k)
          f+=2.*q[((k*o+k)*v+a)*v+c]-p[((k*v+c)*v+a)*o+k];
        buffer[a*v+c]=f;
      }
    }
    gemm('N','T',o,v,v,-1.,t1,buffer,1.,r1);
  }
};

}  // namespace residual_detail

inline size_t residual_extra(const Data& d) {
  const size_t w=residual_detail::width(d);
  const size_t max_words=std::numeric_limits<size_t>::max()/sizeof(double);
  if (d.v>max_words/d.v/2)
    throw std::length_error("Wide CCSD virtual dimension overflow");
  const size_t panel=d.v*d.v+residual_detail::triangle(d.v);
  if (w>max_words/panel/w) throw std::length_error("Wide CCSD panel overflow");
  return w*w*panel;
}

inline void residual_wide(Engine& engine,const Data& d,const double* t,double* r,double* scratch) {
  std::unique_ptr<double[]> buffer(new double[residual_extra(d)]);
  residual_detail::Backend backend{engine,d,scratch,buffer.get()};
  const size_t x=d.o*d.v;
  residual<residual_detail::Backend,true>(backend,d.o,d.v,t,t+x,d.oooo,d.ovoo,d.ovov,
                                         d.oovv,nullptr,d.fov,d.foo,d.fvv,r,r+x,scratch);
}

} } }
