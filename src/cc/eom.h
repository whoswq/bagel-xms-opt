// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/eom_sigma.h>
#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>

#ifdef __CUDACC__
#define EOM_HD __host__ __device__
#else
#define EOM_HD
#endif

namespace bagel { namespace cc { namespace eom {
using Vector=std::vector<double>;
struct Ritz {
  Vector omega, imag, coeff;
};
Vector guess(size_t,size_t,const double*,const double*,const double*,int,bool packed_oovv=false);
Ritz project(Vector,int,int);
Vector ritz_basis(const Ritz&,int,int,const Vector& previous={},int old=0);
Vector whiten(Vector,int);

// Store (ia,jb) lower triangles, scaled to preserve the norm of the full
// spatial amplitudes. Only the current direction and image need expansion.
struct Plan {
  size_t dim,block,direction=0,image=0,scratch=0,small=0,fold=0,ladder=0,words=0,host=0;
  int keep=0,space;
  LadderPlan plan;
  Plan(const Layout& l,const EomOptions& e,size_t budget,size_t host_available=0)
    : dim(l.x+pairs(l.x)), block(e.roots+1), space(e.space), plan(l,0) {
    if (!e.roots || !budget) return;
    // The single-excitation transform costs O(o^2 v^4) once. Amortize
    // over enough iterations before spending memory on the extra ov^3.
    // Prefer a persistent Gram with this transform over a complete
    // pair cache without it. Reordering the Gram costs no extra GEMMs.
    const bool amortize=l.x>=512 && l.v<=16*l.o && e.maxiter*l.o>=2*l.v;
    const int minimum=2*int(block);
    for (int tier=0;tier<=1;++tier) {
      for (int cache=amortize;cache>=0;--cache) {
        for (int offload=0;offload<=int(host_available!=0);++offload) {
          for (space=e.space;space>=minimum;--space) {
            keep=std::min(2*int(block),space-int(block));
            const size_t vectors=(2*space+block+keep)*dim;
            host=offload ? vectors+l.x+space*space : 0;
            if (host>host_available) continue;
            direction=offload ? dim : vectors;
            image=direction+l.n;
            scratch=image+l.n;
            small=scratch+eom_sigma_size(l.o,l.v)+l.x;
            fold=small+space*space;
            ladder=fold+(cache ? eom_fold_size(l.o,l.v) : 0);
            if (budget<=ladder) continue;
            plan=LadderPlan(l,budget-ladder,true);
            if (!plan.tile || !(plan.cached || plan.gram_words || tier==1)) continue;
            // Avoid repeated short restarts if RAM can hold the basis.
            if (!offload && space<e.space && host_available>=
                (2*e.space+block+keep)*dim+l.x+e.space*e.space) break;
            words=ladder+plan.words;
            return;
          }
        }
      }
    }
  }
  // Put the persistent storage at the high end of one shared arena. A
  // Gram matrix is the suffix of both plans, even if stripe widths differ.
  bool shares_ladder(const LadderPlan& ground) const {
    return words && ((plan.cached && ground.cached && plan.words==ground.words) ||
                     (plan.gram_words && plan.gram_words==ground.gram_words));
  }
};

struct Pair {
  int ia,jb,ijab,jiba;
  EOM_HD Pair(int o,int v,int p) {
    ia=first(p);
    jb=p-triangular(ia);
    const int i=ia/v,j=jb/v,a=ia%v,b=jb%v;
    ijab=((i*o+j)*v+a)*v+b;
    jiba=((j*o+i)*v+b)*v+a;
  }
};

struct Expand {
  int o,v,x;
  const double* in;
  double* out;
  EOM_HD void operator()(size_t k) const {
    if (k<x) {out[k]=in[k]; return;}
    const Pair p(o,v,int(k)-x);
    const double a=in[k]*(p.ia==p.jb ? 1. : 0.7071067811865475244);
    out[x+p.ijab]=a;
    if (p.ia!=p.jb) out[x+p.jiba]=a;
  }
};

struct Gaps {
  int o,v,x;
  const double* eps;
  EOM_HD double single(int ia) const {return eps[o+ia%v]-eps[ia/v];}
};

// The CC generator omits the orbital diagonal from the Jacobi numerator.
// Restore + (epsilon_a - epsilon_i) R, and similarly for a double.
struct Compress {
  Gaps g;
  const double *r,*s;
  double* out;
  EOM_HD void operator()(size_t k) const {
    if (k<g.x) {out[k]=s[k]+g.single(k)*r[k]; return;}
    const Pair p(g.o,g.v,int(k)-g.x);
    const double a=s[g.x+p.ijab], b=s[g.x+p.jiba];
    out[k]=(p.ia==p.jb ? a : (a+b)*0.7071067811865475244)
           +(g.single(p.ia)+g.single(p.jb))*r[k];
  }
};

struct Correction {
  Gaps g;
  const double* diag;
  double omega;
  double* r;
  EOM_HD void operator()(size_t k) const {
    double d=omega;
    if (k<g.x) d-=diag[k];
    else {
      const int p=int(k)-g.x, ia=first(p);
      d-=g.single(ia)+g.single(p-triangular(ia));
    }
    r[k]/=::fabs(d)<1.e-5 ? (d>=0 ? 1.e-5 : -1.e-5) : d;
  }
};

struct Defect {
  const double* v;
  double* s;
  double omega;
  EOM_HD void operator()(size_t k) const { s[k]-=omega*v[k]; }
};

enum class Pass { seed, search, verify };

// Shared by the resident CPU/CUDA solver and the tiled DF engine.
// V, AV, the current Ritz block and its residual may live in different stores.
template<class Backend,class Transfer,class Action>
void davidson(Backend& B,Transfer io,Action apply,const EomOptions& opt,EomResult& result,
              Gaps gap,const double* diag,int dim,int space,int keep,
              double* V,double* AV,double* x,double* r,double* small,bool shared_ritz=false) {
  using namespace std;
  const size_t n=gap.x+pairs(gap.x);
  const int roots=opt.roots;
  int old=0;
  auto gram=[&](const double* a,int m,const double* b,int k) {
    Vector h(m*k);
    B.gemm('N','T',m,k,n,1.,a,b,0.,small);
    io.get(h.data(),small,h.size());
    return h;
  };
  auto mix=[&](const Vector& c,int m,const double* a,double* dest) {
    io.put(small,c.data(),c.size());
    B.gemm('N','N',c.size()/m,n,m,1.,small,a,0.,dest);
  };
  Vector H, previous;
  for(int step=1;step<=opt.maxiter;++step) {
    for(int i=old;i<dim;++i) {
      apply(V+i*n,AV+i*n,step==1 ? Pass::seed : Pass::search);
      ++result.matvecs;
    }
    // Extend both rectangular borders. A is non-Hermitian.
    Vector next(dim*dim);
    if (old) {
      const auto h=gram(AV,old,V+old*n,dim-old);
      for(int i=0;i<old;++i) {
        copy_n(H.data()+i*old,old,next.data()+i*dim);
        copy_n(h.data()+i*(dim-old),dim-old,next.data()+i*dim+old);
      }
    }
    const auto border=gram(AV+old*n,dim-old,V,dim);
    copy(border.begin(),border.end(),next.begin()+old*dim);
    H.swap(next);
    const Ritz y=project(H,dim,roots);
    const int k=y.omega.size();
    mix(y.coeff,dim,V,x);
    mix(y.coeff,dim,AV,r);
    bool real=true;
    for(int j=0;j<k;++j) {
      B.map(n,Defect{x+j*n,r+j*n,y.omega[j]});
      if (y.imag[j]!=0.) {
        real=false;
        const int other=y.imag[j]>0 ? j+1 : j-1;
        B.map(n,Defect{x+other*n,r+j*n,-y.imag[j]});
      }
    }
    auto norms=[&]() {
      const auto h=gram(r,k,r,k);
      Vector err(k);
      for(int j=0;j<k;++j) {
        err[j]=sqrt(h[j*k+j]);
        if (!isfinite(err[j])) throw runtime_error("Nonfinite EOM-CCSD residual");
      }
      return err;
    };
    Vector err=norms();
    const double worst=*max_element(err.begin(),err.end());
    ostringstream line;
    line<<setprecision(12)<<"EOM_ITER step="<<step<<" space="<<dim<<" max_residual="<<worst
        <<" complex="<<!real<<" omega=";
    for(int j=0;j<k;++j) line<<(j?",":"")<<y.omega[j];
    cout<<line.str()<<endl;
    if (worst<=opt.threshold) {
      if (!real) throw runtime_error("EOM-CCSD complex target pair in converged subspace");
      // A defective projected matrix can give several normalized vectors
      // along the same direction. Test rank without rotating the eigenvectors.
      if (k>1) ritz_basis(y,dim,k);
      const auto metric=gram(x,k,x,k);
      for(int j=0;j<k;++j)
        if (!(abs(metric[j*k+j]-1.)<1.e-7))
          throw runtime_error("Invalid EOM-CCSD right eigenvector norm");
      // Tiled solves borrow the action arena for Ritz vectors. At
      // acceptance V and AV are dead. Move the candidate block before
      // expanding the next direction, including for multiple roots.
      if (shared_ritz) {
        io.copy(V,x,k*n);
        x=V;
        r=AV;
      }
      // Reapply the complete Jacobian, independently of stored AV and
      // the restart history. Never accept a projected residual alone.
      for(int j=0;j<k;++j) {
        apply(x+j*n,r+j*n,Pass::verify);
        ++result.matvecs;
        B.map(n,Defect{x+j*n,r+j*n,y.omega[j]});
      }
      err=norms();
      if (*max_element(err.begin(),err.end())>opt.threshold)
        throw runtime_error("EOM-CCSD final Jacobian residual check failed");
      result.omega=y.omega;
      result.residual=err;
      result.iterations=step;
      result.gpu=B.device;
      return;
    }
    if (step==opt.maxiter) break;
    int count=0;
    for(int j=0;j<k;++j) {
      if (err[j]<=opt.threshold) continue;
      if (count!=j) io.copy(r+count*n,r+j*n,n);
      B.map(n,Correction{gap,diag,y.omega[j],r+count*n});
      ++count;
    }
    if (dim+count>space) {
      const auto q=ritz_basis(y,dim,keep,previous,old);
      const int kept=q.size()/dim;
      mix(q,dim,V,x);
      io.copy(V,x,kept*n);
      mix(q,dim,AV,x);
      io.copy(AV,x,kept*n);
      dim=kept;
      H=gram(AV,kept,V,kept);
      previous.clear();
    } else previous=y.coeff;
    old=dim;
    // Two block Gram-Schmidt passes and rank-revealing orthogonalization.
    for(int pass=0;pass<2;++pass) {
      double* a=pass ? x : r;
      double* b=pass ? V+dim*n : x;
      B.gemm('N','T',count,dim,n,1.,a,V,0.,small);
      B.gemm('N','N',count,n,dim,-1.,small,V,1.,a);
      const Vector c=whiten(gram(a,count,a,count),count);
      if (c.empty()) throw runtime_error("EOM-CCSD Davidson correction space exhausted");
      mix(c,count,a,b);
      count=c.size()/count;
    }
    dim+=count;
  }
  throw runtime_error("EOM-CCSD did not converge within eom_maxiter");
}


// Host BLAS keeps the full V and AV in RAM when the device only has
// room for the Jacobian. Each application transfers one packed pair.
using Action=std::function<void(const double*,double*,Pass)>;
void host_davidson(const Plan&,const EomOptions&,EomResult&,Gaps,const Vector&,
                   int,const Vector&,Action);

template<class Backend,class Transfer>
void solve(Backend& B,Transfer io,const Plan& p,const EomOptions& opt,const double* host_g,
           const double* t,double* mem,EomResult& result,bool reuse=false) {
  using namespace std;
  const Layout& l=B.l;
  const size_t n=p.dim;
  const int roots=opt.roots;
  const double* g=B.g;
  const Gaps gap{int(l.o),int(l.v),int(l.x),g};
  double *u=mem+p.direction,*s=mem+p.image,*scratch=mem+p.scratch,*small=mem+p.small;
  int dim=min<int>(l.x,2*roots+2);
  dim=min(dim,p.space);
  cout<<"EOM_PLAN backend="<<(B.device?"gpu":"cpu")<<" nroots="<<roots
      <<" dim="<<n<<" space="<<p.space<<" guesses="<<dim
      <<" ladder="<<p.plan.name()<<" tile="<<p.plan.tile
      <<" workspace_bytes="<<p.words*sizeof(double)<<" ladder_reused="<<reuse
      <<" host_vector_bytes="<<8*p.host<<" fold_bytes="<<8*(p.ladder-p.fold)<<endl;
  const auto seeds=guess(l.o,l.v,host_g,host_g+l.ovov,host_g+l.oovv,dim);
  if (!reuse && (p.plan.cached || p.plan.gram_words)) prepare_ladder(B,l,g+l.vv,B.work);
  double* diag=small-l.x;
  double* fold=p.ladder>p.fold ? mem+p.fold : nullptr;
  eom_prepare(B,l,g,t,scratch,diag,fold);
  auto apply=[&](const double* a,double* b,Pass pass) {
    B.map(n,Expand{gap.o,gap.v,gap.x,a,u});
    if constexpr (Backend::device) B.start_action(pass,result);
    // The acceptance residual always uses the original, unfolded graph.
    eom_sigma(B,l,g,t,u,s,scratch,pass==Pass::verify ? nullptr : fold,pass==Pass::seed);
    if constexpr (Backend::device) B.end_action();
    B.map(n,Compress{gap,a,s,b});
  };
  if (p.host) {
    Vector diagonal(l.x);
    io.get(diagonal.data(),diag,l.x);
    host_davidson(p,opt,result,Gaps{gap.o,gap.v,gap.x,host_g},diagonal,dim,seeds,
      [&](const double* a,double* b,Pass pass) {
        io.put(mem,a,n);
        apply(mem,mem,pass);
        io.get(b,mem,n);
      });
    result.gpu=B.device;
    result.host_vectors=true;
    return;
  }
  double *V=mem,*AV=V+p.space*n,*x=AV+p.space*n,*r=x+p.keep*n;
  io.zero(V,n*dim);
  for(int j=0;j<dim;++j) io.put(V+j*n,seeds.data()+j*l.x,l.x);
  davidson(B,io,apply,opt,result,gap,diag,dim,p.space,p.keep,V,AV,x,r,small);
}

} } }
#undef EOM_HD
