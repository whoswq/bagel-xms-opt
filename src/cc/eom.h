// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/eom_sigma.h>
#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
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
Vector secant_basis(const Ritz&,int,const Vector&,int,double,int&);
struct Evaluation {
  bool verify;
  double model_residual;
};
using Folded=std::function<void(const double*,double*,double,Evaluation)>;
using Feedback=std::function<void(const double*,double,double*,double*,size_t,Evaluation)>;

// Intermediate cubes include a=b=c, but skip i=j=k. Canonical
// orbitals need not be sorted within either occupied or virtual space.
inline double triples_pole(size_t o,size_t v,const double* eps) {
  const auto top=std::max_element(eps,eps+o);
  double second=top==eps ? eps[1] : eps[0];
  for (size_t i=0;i<o;++i)
    if (eps+i!=top) second=std::max(second,eps[i]);
  return 3.*(*std::min_element(eps+o,eps+o+v))-2.*(*top)-second;
}

// Store (ia,jb) lower triangles, scaled to preserve the norm of the full
// spatial amplitudes. Only the current direction and image need expansion.
struct Plan {
  size_t dim,block,direction=0,image=0,scratch=0,small=0,fold=0,ladder=0,words=0,host=0;
  size_t response=0,feedback=0;
  int keep=0,space;
  LadderPlan plan;
  Plan(const Layout& l,const EomOptions& e,size_t budget,size_t host_available=0,size_t triples=0)
    : dim(l.x+pairs(l.x)), block(e.roots+1), space(e.space), plan(l,0) {
    if (!e.roots || !budget) return;
    feedback=triples;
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
            response=small+space*space;
            fold=response+(feedback ? dim+feedback : 0);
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

// A folded calculation must fit a true Jacobian action as well as all
// retained SD directions. Never silently drop triples to fit a budget.
template<class Sizer>
Plan response_plan(const Layout& l,const EomOptions& e,size_t budget,size_t host,Sizer size) {
  if (!e.roots || !l.oo) return Plan(l,e,budget,host);
  const size_t block=e.roots+1,space=2*block,dim=l.x+pairs(l.x);
  const size_t stripe=4*l.I*l.P+l.v*(l.v*l.v+2*l.P);
  const size_t minimum=(2*space+2*block+1)*dim+2*l.n+eom_sigma_size(l.o,l.v)
                        +l.x+space*space+stripe;
  const size_t need=budget>minimum ? size(l,budget-minimum) : 0;
  return Plan(l,e,need ? budget : 0,0,need);
}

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
              double* V,double* AV,double* x,double* r,double* small,bool shared_ritz=false,
              Folded folded={},double* temp=nullptr) {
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
  Vector H, previous, anchor;
  double target=1.e-3;
  int last_full=0,refreshes=0,secants=0,anchor_dim=0;
  Vector last_error,frequency;
  int skipped=0;
  bool force=false,plain=false;
  int olsen=0,unscaled=0;
  for(int step=1;step<=opt.maxiter;++step) {
    for(int i=old;i<dim;++i) {
      apply(V+i*n,AV+i*n,step==1 ? Pass::seed : Pass::search);
      ++result.matvecs;
    }
    // Extend both rectangular borders. A is non-Hermitian.
    if (old<dim) {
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
    }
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
        if (!isfinite(err[j])) throw runtime_error("Nonfinite EOM residual");
      }
      return err;
    };
    Vector err=norms();
    double worst=*max_element(err.begin(),err.end());
    // Between folded evaluations iterate on the much cheaper SD
    // Jacobian, corrected on the latest Ritz directions. For a full
    // evaluation, AV += D^T (sigma - C AV) with C D^T = I is exact on
    // the current block. Keep independent previous actions as secants.
    const bool full=folded && real && (worst<=std::max(target,opt.threshold)
                   || step-last_full>=(last_full ? 6 : 8) || force || step==opt.maxiter);
    int deferred=0;
    if (full) {
      last_full=step;
      ++refreshes;
      const auto dual=secant_basis(y,dim,anchor,anchor_dim,opt.threshold,secants);
      // Defer an already converged direction for at most one refresh.
      // Require a stable root and a small model residual. If the other
      // roots catch up on this step, evaluate the deferred rows as well.
      vector<bool> wait(k);
      if (!force && anchor_dim && worst>opt.threshold && step<opt.maxiter) {
        for (int j=0;j<k;++j) {
          if (last_error[j]>opt.threshold || err[j]>opt.threshold ||
              abs(y.omega[j]-frequency[j])>opt.threshold) continue;
          const auto start=anchor.begin()+j*anchor_dim;
          const double dot=inner_product(start,start+anchor_dim,y.coeff.begin()+j*dim,0.);
          if (abs(dot)>1.-1.e-12) {
            wait[j]=true;
            ++deferred;
          }
        }
      }
      force=false;
      anchor=y.coeff;
      anchor_dim=dim;
      frequency=y.omega;
      auto refresh=[&](int j) {
        folded(x+j*n,temp,y.omega[j],{false,err[j]});
        ++result.matvecs;
        double* row=r+j*n;
        B.map(n,Defect{temp,row,1.});
        B.map(n,Defect{x+j*n,row,-y.omega[j]});
        io.put(small,dual.data()+j*dim,dim);
        B.gemm('N','N',dim,n,1,-1.,small,row,1.,AV);
        io.copy(row,temp,n);
        B.map(n,Defect{x+j*n,row,y.omega[j]});
      };
      for (int j=0;j<k;++j) if (!wait[j]) refresh(j);
      err=norms();
      worst=*max_element(err.begin(),err.end());
      if (deferred && worst<=opt.threshold) {
        for (int j=0;j<k;++j) if (wait[j]) refresh(j);
        err=norms();
        worst=*max_element(err.begin(),err.end());
        deferred=0;
      }
      last_error=err;
      if (deferred) {
        skipped+=deferred;
        for (int j=0;j<k;++j) if (wait[j]) last_error[j]=numeric_limits<double>::infinity();
      }
      H=gram(AV,dim,V,dim);
      target=.10*worst;
    }
    ostringstream line;
    line<<setprecision(12)<<"EOM_ITER step="<<step<<" space="<<dim<<" max_residual="<<worst
        <<" complex="<<!real;
    if (folded) line<<" full="<<full<<" deferred="<<deferred;
    line<<" omega=";
    for(int j=0;j<k;++j) line<<(j?",":"")<<y.omega[j];
    cout<<line.str()<<endl;
    if (worst<=opt.threshold) {
      if (!real) throw runtime_error("EOM complex target pair in converged subspace");
      if (folded && !full) throw logic_error("EOM-CC3 requires a complete residual");
      // A defective projected matrix can give several normalized vectors
      // along the same direction. Test rank without rotating the eigenvectors.
      if (k>1) ritz_basis(y,dim,k);
      const auto metric=gram(x,k,x,k);
      for(int j=0;j<k;++j)
        if (!(abs(metric[j*k+j]-1.)<1.e-7))
          throw runtime_error("Invalid EOM right eigenvector norm");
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
        if (folded) folded(x+j*n,r+j*n,y.omega[j],{true,0.});
        else apply(x+j*n,r+j*n,Pass::verify);
        ++result.matvecs;
        B.map(n,Defect{x+j*n,r+j*n,y.omega[j]});
      }
      err=norms();
      if (*max_element(err.begin(),err.end())>opt.threshold)
        throw runtime_error(folded ? "EOM-CC3 final Jacobian residual check failed" :
                                     "EOM-CCSD final Jacobian residual check failed");
      // Character of the normalized SD projection, in the active RHF
      // orbital ordering. This is not an oscillator strength.
      Vector singles(gap.x);
      for (int j=0;j<k;++j) {
        io.get(singles.data(),x+j*n,gap.x);
        double weight=0.;
        int lead=0;
        for (int i=0;i<gap.x;++i) {
          weight+=singles[i]*singles[i];
          if (abs(singles[i])>abs(singles[lead])) lead=i;
        }
        ostringstream summary;
        summary<<setprecision(12)<<"EOM_SINGLES root="<<j+1<<" norm2="<<weight
               <<" occupied="<<lead/gap.v<<" virtual="<<lead%gap.v<<" abs="<<abs(singles[lead]);
        cout<<summary.str()<<endl;
      }
      result.omega=y.omega;
      result.residual=err;
      result.iterations=step;
      if (folded)
        cout<<"EOM_CC3_INNER refreshes="<<refreshes<<" model_steps="<<step-refreshes
            <<" secants="<<secants<<" olsen="<<olsen<<" unscaled="<<unscaled<<" skipped="<<skipped<<endl;
      result.gpu=B.device;
      return;
    }
    if (step==opt.maxiter) break;
    int count=0;
    for(int j=0;j<k;++j) {
      if (err[j]<=opt.threshold) continue;
      if (count!=j) io.copy(r+count*n,r+j*n,n);
      double* row=r+count*n;
      if (folded && real) {
        // Olsen's projected diagonal correction Q(r - alpha*x),
        // Q=(omega-D)^-1, is orthogonal to x. Near a singular
        // constraint or after rank loss try the residual itself.
        const double* v=x+j*n;
        if (!plain) {
          io.copy(temp,v,n);
          B.map(n,Correction{gap,diag,y.omega[j],temp});
          B.gemm('N','T',1,1,n,1.,temp,row,0.,small);
          B.gemm('N','T',1,1,n,1.,temp,v,0.,small+1);
          double dot[2];
          io.get(dot,small,2);
          if (std::abs(dot[1])>1.e-10 && std::abs(dot[0])<1.e3*err[j]*std::abs(dot[1])) {
            B.map(n,Defect{v,row,dot[0]/dot[1]});
            B.map(n,Correction{gap,diag,y.omega[j],row});
            ++olsen;
          } else ++unscaled;
        } else ++unscaled;
      } else B.map(n,Correction{gap,diag,y.omega[j],row});
      ++count;
    }
    plain=false;
    if (dim+count>space) {
      const bool retain=!full && anchor_dim;
      const auto q=retain ? ritz_basis(y,dim,keep,anchor,anchor_dim)
                          : ritz_basis(y,dim,keep,previous,old);
      const int kept=q.size()/dim;
      if (anchor_dim) {
        Vector next(roots*kept);
        for (int i=0;i<roots;++i)
          for (int j=0;j<kept;++j)
            for (int a=0;a<anchor_dim;++a)
              next[i*kept+j]+=anchor[i*anchor_dim+a]*q[j*dim+a];
        anchor.swap(next);
        anchor_dim=kept;
      }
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
      // A frequency update alone can change the residual even in a
      // complete SD subspace. Reproject the updated model in that case.
      if (c.empty() && folded && real) { force=true; plain=full; count=0; break; }
      if (c.empty()) throw runtime_error("EOM Davidson correction space exhausted");
      mix(c,count,a,b);
      count=c.size()/count;
    }
    dim+=count;
  }
  throw runtime_error(folded ? "EOM-CC3 did not converge within eom_maxiter" :
                               "EOM-CCSD did not converge within eom_maxiter");
}


// Host BLAS keeps the full V and AV in RAM when the device only has
// room for the Jacobian. Each application transfers one packed pair.
using Action=std::function<void(const double*,double*,Pass)>;
void host_davidson(const Plan&,const EomOptions&,EomResult&,Gaps,const Vector&,
                   int,const Vector&,Action);

template<class Backend,class Transfer>
void solve(Backend& B,Transfer io,const Plan& p,const EomOptions& opt,const double* host_g,
           const double* t,double* mem,EomResult& result,bool reuse=false,Feedback triples={}) {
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
  if (bool(l.oo)!=bool(p.feedback) || (p.feedback && (!triples || p.host)))
    throw logic_error("Inconsistent EOM-CC3 response workspace");
  auto apply=[&](const double* a,double* b,Pass pass) {
    B.map(n,Expand{gap.o,gap.v,gap.x,a,u});
    if constexpr (Backend::device) B.start_action(pass,result);
    // The acceptance residual always uses the original, unfolded graph.
    eom_sigma(B,l,g,t,u,s,scratch,pass==Pass::verify ? nullptr : fold,pass==Pass::seed);
    if constexpr (Backend::device) B.end_action();
    B.map(n,Compress{gap,a,s,b});
  };
  Folded folded;
  int actions=0;
  if (p.feedback) {
    // Conservative lower bound including intermediate zero-spin cubes.
    const double pole=triples_pole(l.o,l.v,host_g);
    folded=[&,pole](const double* a,double* b,double omega,Evaluation mode) {
      if (!(omega<pole-1.e-10))
        throw runtime_error("EOM-CC3 frequency outside the supported sub-pole region");
      B.map(n,Expand{gap.o,gap.v,gap.x,a,u});
      if constexpr (Backend::device) if (mode.verify) B.start_action(Pass::verify,result);
      eom_sigma(B,l,g,t,u,s,scratch,nullptr,false);
      triples(u,omega,s,mem+p.response+n,p.feedback,mode);
      if constexpr (Backend::device) if (mode.verify) B.end_action();
      B.map(n,Compress{gap,a,s,b});
      ++actions;
    };
  }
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
  davidson(B,io,apply,opt,result,gap,diag,dim,p.space,p.keep,V,AV,x,r,small,false,
           folded,mem+p.response);
  if (folded)
    cout<<"EOM_CC3 backend="<<(B.device?"gpu":"cpu")<<" actions="<<actions
        <<" feedback_bytes="<<8*p.feedback<<" verification=fp64"<<endl;
}

} } }
#undef EOM_HD
