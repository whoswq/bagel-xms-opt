// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <src/cc/wide.h>
#include <src/cc/triples_spin.h>
#include <cmath>
#include <iostream>
#include <memory>

namespace bagel { namespace cc { namespace wide {
namespace wide_t {

struct Plan {
  size_t block, inner, slab, pair, cube, stride, words;

  explicit Plan(const Data& d) {
    const size_t o=d.o, v=d.v, q=d.q, lp=std::numeric_limits<int>::max();
    const size_t limit=std::numeric_limits<std::ptrdiff_t>::max()/sizeof(double);
    if (!o || !v || !q || !d.tile || o>lp/o/o || v>lp || q>lp ||
        o*v>(limit-o*v)/(o*v) || v>limit/v/q || o>limit/o/o/v || o>limit/v/q)
      throw std::length_error("CCSD(T) wide dimensions outside addressable range");
    // Cache three external T2 slabs and the six ordered DF panels. Keep
    // (ia|bf) below 1 GiB across panels where a single pair permits.
    block=std::min({d.tile,std::max<size_t>(1,v/2),lp/v});
    const size_t pair_limit=(size_t(1)<<30)/sizeof(double)/6/o/v;
    while (block>1 && block>pair_limit/block) --block;
    // The eight raw/temporary cubes share at most 512 MiB for o <= 200.
    // A separate inner width avoids re-reading mapped T2 on each cube.
    inner=std::min(block,std::max<size_t>(1,200/o));
    stride=3*block*o;
    if (stride>lp || block>lp/o/o)
      throw std::length_error("CCSD(T) wide triples need a smaller tile");
    slab=block*o*(o*v+o*o+q);
    pair=block*o*block*v;
    const size_t side=inner*o;
    cube=side*side*side;
    words=3*slab+6*pair+stride+stride*stride+8*cube+side*side;
    if (words>limit) throw std::length_error("CCSD(T) wide workspace overflow");
  }
};

struct Slice {
  size_t first, n;
  double *t, *h, *ov;
};

struct Workspace {
  const Data& d;
  const Plan& plan;
  Engine& engine;
  const double* t;
  std::unique_ptr<double[]> memory;
  Slice axes[3]{};
  double *singles, *g, *particle, *hole, *cross;
  double* storage[3][3]{};
  double* panels[3][3]{};
  double* raw[6]{};

  Workspace(const Data& data,const Plan& p,Engine& e,const double* amplitudes)
      : d(data), plan(p), engine(e), t(amplitudes), memory(new double[p.words]) {
    double* next=memory.get()+3*p.slab;
    for (int x=0;x<3;++x)
      for (int y=0;y<3;++y) if (x!=y) {
        storage[x][y]=next;
        next+=p.pair;
      }
    singles=next;
    g=singles+p.stride;
    particle=g+p.stride*p.stride;
    hole=particle+p.cube;
    cross=hole+7*p.cube;
  }

  // A slab persists across all inner-block triples. At fixed c, the
  // contiguous rows of T[c,j,k,f] are read from t[k,j,c,f].
  void load(int x,size_t first) {
    const size_t o=d.o, v=d.v, q=d.q, n=std::min(plan.block,v-first);
    const size_t oo=o*o;
    double* base=memory.get()+x*plan.slab;
    axes[x]={first,n,base,base+n*oo*v,base+n*oo*v+n*oo*o};
    if (x && axes[x-1].first==first) {
      axes[x]=axes[x-1];
      std::copy_n(singles+(x-1)*plan.block*o,n*o,singles+x*plan.block*o);
    } else {
      auto& s=axes[x];
      const double* t2=t+o*v;
      #pragma omp parallel for schedule(static) if(n*oo*v>65536)
      for (size_t kj=0;kj<oo;++kj) {
        const size_t jk=(kj%o)*o+kj/o;
        for (size_t a=0;a<n;++a)
          std::copy_n(t2+(kj*v+first+a)*v,v,s.t+(a*oo+jk)*v);
      }
      for (size_t a=0;a<n;++a)
        for (size_t i=0;i<o;++i) {
          const size_t ia=i*v+first+a;
          singles[(x*plan.block+a)*o+i]=t[ia];
          std::copy_n(d.ovoo+ia*oo,oo,s.h+(a*o+i)*oo);
          std::copy_n(d.ov+ia*q,q,s.ov+(a*o+i)*q);
        }
    }
    for (int y=0;y<x;++y) panels[x][y]=panels[y][x]=nullptr;
    for (int y=0;y<x;++y) {
      // Only the three upper off-diagonal blocks enter the spin sum.
      const auto& a=axes[y];
      const auto& b=axes[x];
      for (size_t ai=0;ai<a.n*o;++ai) {
        const size_t ia=(ai%o)*v+a.first+ai/o;
        double* row=g+(y*plan.block*o+ai)*plan.stride+x*plan.block*o;
        for (size_t j=0;j<o;++j)
          for (size_t u=0;u<b.n;++u)
            row[u*o+j]=d.ovov[(ia*o+j)*v+b.first+u];
      }
      build_panel(y,x);
      build_panel(x,y);
    }
  }

  // (ia|bf) in [b-block,a,i,b,f] order. The largest contraction can
  // consume a contiguous [a,i,b] by f view with no further packing.
  void build_panel(int x,int y) {
    const auto& a=axes[x];
    const auto& b=axes[y];
    // Equal external blocks can reference the same ordered integral.
    // Later axes may still hold panels from the preceding outer step.
    const int last=std::max(x,y);
    for (int i=0;i<=last;++i)
      for (int j=0;j<=last;++j)
        if (panels[i][j] && axes[i].first==a.first && axes[j].first==b.first) {
          panels[x][y]=panels[i][j];
          return;
        }
    panels[x][y]=storage[x][y];
    for (size_t j=0;j<b.n;j+=plan.inner) {
      const size_t nb=std::min(plan.inner,b.n-j);
      engine.gemm('N','T',a.n*d.o,nb*d.v,d.q,1.,a.ov,d.vv+(b.first+j)*d.v*d.q,
                  0.,panels[x][y]+j*a.n*d.o*d.v);
    }
  }

  // Raw W = (ia|bf) t(kj;cf) - (ia|jm) t(mk;bc).
  // Only [a,b,c] in the current inner blocks is live. Both contractions
  // use the same T2 slabs, with a small bc-by-km gather for the hole term.
  void contract(int x,int y,int z,const size_t* offset,const size_t* n,double* out) {
    const size_t o=d.o, v=d.v, oo=o*o, na=n[x], nb=n[y], nc=n[z];
    const auto& a=axes[x];
    const auto& b=axes[y];
    const auto& c=axes[z];
    const double* eri=panels[x][y]+(offset[y]*a.n+offset[x]*nb)*o*v;
    engine.gemm('N','T',na*o*nb,nc*oo,v,1.,eri,c.t+offset[z]*oo*v,0.,particle);
    for (size_t u=0;u<nb;++u)
      for (size_t km=0;km<oo;++km)
        for (size_t w=0;w<nc;++w)
          cross[(u*nc+w)*oo+km]=b.t[((offset[y]+u)*oo+km)*v+c.first+offset[z]+w];
    engine.gemm('N','T',na*oo,nb*nc*o,o,1.,a.h+offset[x]*oo*o,cross,0.,hole);

    // [a,i,b,c,j,k] and [a,i,j,b,c,k] -> [a,b,c,i,j,k].
    #pragma omp parallel for schedule(static) if(na*nb*nc*oo*o>65536)
    for (size_t ai=0;ai<na*o;++ai) {
      for (size_t bc=0;bc<nb*nc;++bc) {
        double* dst=out+((ai/o*nb*nc+bc)*o+ai%o)*oo;
        const double* src=particle+(ai*nb*nc+bc)*oo;
        for (size_t j=0;j<o;++j) {
          const double* sub=hole+((ai*o+j)*nb*nc+bc)*o;
          #pragma omp simd
          for (size_t k=0;k<o;++k) dst[j*o+k]=src[j*o+k]-sub[k];
        }
      }
    }
  }

  double evaluate(const size_t* offset) {
    using triples_detail::permutations;
    const size_t o=d.o, cube=o*o*o;
    size_t first[3], n[3];
    for (int x=0;x<3;++x) {
      first[x]=axes[x].first+offset[x];
      n[x]=std::min(plan.inner,axes[x].n-offset[x]);
    }
    if (first[0]==first[2] && n[0]==1) return 0.;
    for (int p=0;p<6;++p) {
      const int x=permutations[p][0], y=permutations[p][1], z=permutations[p][2];
      int r=0;
      while (r<p && (first[permutations[r][0]]!=first[x] || first[permutations[r][1]]!=first[y])) ++r;
      if (r<p) raw[p]=raw[r];
      else {
        raw[p]=hole+(p+1)*plan.cube;
        contract(x,y,z,offset,n,raw[p]);
      }
    }
    double sum=0.;
    const int labels=int(3*plan.block), occ=int(o);
    const size_t rows=n[0]*n[1]*n[2]*o;
    #pragma omp parallel for reduction(+:sum) schedule(dynamic,4) if(rows*o*o>65536)
    for (size_t row=0;row<rows;++row) {
      const size_t abc=row/o;
      const size_t u[3]={abc/(n[1]*n[2]),abc/n[2]%n[1],abc%n[2]};
      const size_t a=first[0]+u[0], b=first[1]+u[1], c=first[2]+u[2];
      if (a<b || b<c || a==c) continue;
      const double* w[6];
      for (int p=0;p<6;++p) {
        const int x=permutations[p][0], y=permutations[p][1], z=permutations[p][2];
        w[p]=raw[p]+((u[x]*n[y]+u[y])*n[z]+u[z])*cube;
      }
      const int aa=int(offset[0]+u[0]), bb=int(plan.block+offset[1]+u[1]);
      const int cc=int(2*plan.block+offset[2]+u[2]), i=int(row%o);
      const double e=d.eps[i]-d.eps[o+a]-d.eps[o+b]-d.eps[o+c];
      double s=0.;
      for (int j=0;j<=i;++j) {
        const int nk=j+(j!=i);
        #pragma omp simd reduction(+:s)
        for (int k=0;k<nk;++k) {
          const double z=triples_detail::spin_sum<false>(labels,occ,aa,bb,cc,i,j,k,w,
                                                        singles,nullptr,g,nullptr);
          s+=((i==j || j==k) ? .5 : 1.)*z/(e+d.eps[j]+d.eps[k]);
        }
      }
      sum+=((a==b || b==c) ? 1. : 2.)*s;
    }
    return sum;
  }
};

} // namespace wide_t

// Additional host scratch in doubles, excluding mapped input and Engine buffers.
inline size_t triples_extra(const Data& d) {
  return d.o==1 || d.v==1 ? 0 : wide_t::Plan(d).words;
}

inline double triples_wide(Engine& engine,const Data& d,const double* t) {
  if (d.o==1 || d.v==1) return 0.;
  const wide_t::Plan plan(d);
  if (!d.eps || !t || !d.ov || !d.vv || !d.ovoo || !d.ovov)
    throw std::invalid_argument("CCSD(T) wide missing input");
  if (!std::all_of(d.eps,d.eps+d.o+d.v,[](double x){return std::isfinite(x);}) ||
      !(*std::min_element(d.eps+d.o,d.eps+d.o+d.v)-*std::max_element(d.eps,d.eps+d.o)>1.e-12))
    throw std::runtime_error("CCSD(T) wide invalid orbital gap");
  wide_t::Workspace w(d,plan,engine,t);
  std::cout << "CCSD_T_WIDE order=abcijk block=" << plan.block << " inner=" << plan.inner
            << " workspace_bytes=" << plan.words*sizeof(double) << std::endl;
  double energy=0., compensation=0.;
  for (size_t a=0;a<d.v;a+=plan.block) {
    w.load(0,a);
    for (size_t b=0;b<=a;b+=plan.block) {
      w.load(1,b);
      for (size_t c=0;c<=b;c+=plan.block) {
        w.load(2,c);
        size_t offset[3];
        for (offset[0]=0;offset[0]<w.axes[0].n;offset[0]+=plan.inner)
          for (offset[1]=0;offset[1]<w.axes[1].n && b+offset[1]<=a+offset[0];offset[1]+=plan.inner)
            for (offset[2]=0;offset[2]<w.axes[2].n && c+offset[2]<=b+offset[1];offset[2]+=plan.inner) {
              const double y=w.evaluate(offset)-compensation;
              const double tmp=energy+y;
              compensation=(tmp-energy)-y;
              energy=tmp;
            }
      }
    }
  }
  if (!std::isfinite(energy)) throw std::runtime_error("CCSD(T) wide nonfinite correction");
  return energy;
}

} } }
