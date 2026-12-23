// SPDX-License-Identifier: GPL-3.0-or-later
// Compare fused and precontracted Z actions against the original FP64 DF action.
#include <src/util/math/cas_response.h>
#include <src/grad/y_density.h>
#include <src/grad/z_ci.h>
#include <src/grad/ci_projection.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

int main() try {
  using namespace bagel::cas_response;
  using Array = std::vector<double>;
  std::mt19937 rng(240317);
  auto values = [&](int count) {
    Array data(count);
    std::uniform_real_distribution<double> dist(-0.5,0.5);
    for (double& x : data) x=dist(rng);
    return data;
  };

  // Multiple RHS and odd dimensions force tails on both panel axes.
  const int e=59, n=53, o=7, batch=3;
  const auto f=values(e*o*o), d=values(e*n*n);
  const auto z=values(n*o*batch), initial=values(n*o*batch);
  size_t free,total;
  if (cudaMemGetInfo(&free,&total)!=cudaSuccess || !free)
    throw std::runtime_error("no available CUDA device");
  for (int panels : {0, 5, n+3, n+o*batch+3}) {
    Options opt;
    opt.min_flops=0.;
    opt.verify=true;
    // Allow for the handle's internal allocation. A larger operator
    // than the chosen budget must leave the accumulator untouched.
    opt.fraction=double(8*(f.size()+2*z.size()+size_t(panels)*n*e))/free;
    Session session(opt);
    if (!enabled()) throw std::runtime_error("response session unavailable");
    Immutable pinned_f(f.data(),f.size()), pinned_d(d.data(),d.size());
    auto out=initial;
    for (int i=0;i<2;++i) {
      const bool done=orbital_df(e,n,o,batch,f.data(),d.data(),z.data(),out.data());
      if (done!=(panels>0) || !enabled() || (!done && out!=initial))
        throw std::runtime_error("orbital_df verification or fallback failed");
    }
  }
  // Cross both the panel and probe boundaries. F has no occupied-pair
  // symmetry. A different owner at the same address must invalidate G.
  for (int moduli : {18,14}) {
    const int q=513, a=137, h=23;
    auto fdj=values(q*h*h), df=values(q*a*a);
    for (int v=0;v<a;++v)
      for (int u=0;u<v;++u)
        std::copy_n(df.data()+q*(u+a*v),q,df.data()+q*(v+a*u));
    Options opt;
    opt.min_flops=0.;
    opt.verify=true;
    opt.ozaki2=true;
    opt.moduli=moduli;
    Session session(opt);
    auto apply = [&]() {
      for (int nrhs : {2,1}) {
        auto trial=values(a*h*nrhs), out=values(a*h*nrhs);
        if (!orbital_df(q,a,h,nrhs,fdj.data(),df.data(),trial.data(),out.data()) || !enabled())
          throw std::runtime_error("precontracted Z action or fallback failed");
      }
    };
    {
      Immutable right(df.data(),df.size());
      for (int i=0;i<2;++i) {
        fdj[0]+=1.;
        Immutable left(fdj.data(),fdj.size());
        apply();
      }
    }
    Immutable left(fdj.data(),fdj.size());
    for (int i=0;i<2;++i) {
      df[i*q]+=1.; // diagonal, then asymmetric (use the original DF).
      Immutable right(df.data(),df.size());
      apply();
    }
    apply(); // unregistered DF
  }
  // Separable D2 blocks give an independent reference without repeating
  // the large GEMM. Test offsets, padding, opposite pair orders and a
  // missing block in the second target.
  {
    const int q=513, h=16, a=160, c=7, ld=a+1, cols=16*40;
    const size_t panel=q*h*a;
    const auto full=values(panel);
    std::vector<Array> d1{values(ld*a),values(ld*a)}, data(4);
    std::vector<Array> ref(2,Array(panel));
    YTask task{0,h,6,40,0,{{0,13,0,90,{},{}},{1,15,90,70,{},{}}}};
    for (size_t j=0;j<task.terms.size();++j) {
      auto& term=task.terms[j];
      const int width=term.k_sz*term.l_sz;
      const auto u=values(width), v=values(cols);
      Array df(q);
      for (int k=0;k<width;++k) {
        const int col=term.k_off+k%term.k_sz+h*(term.l_off+k/term.k_sz);
        for (int p=0;p<q;++p) df[p]+=u[k]*full[p+q*col];
      }
      for (int t=0;t<2;++t) {
        const bool transpose=j!=size_t(t);
        term.trans.push_back(transpose);
        if (t && j) { term.dptrs.push_back(nullptr); continue; }
        Array& block=data[2*j+t];
        block.resize(width*cols);
        for (int r=0;r<cols;++r) {
          const double scale=(t ? -2. : 1.)*v[r];
          for (int k=0;k<width;++k)
            block[transpose ? r+cols*k : k+width*r]=u[k]*scale;
          for (int p=0;p<q;++p) ref[t][p+q*(r+h*task.j_off)]+=df[p]*scale;
        }
        term.dptrs.push_back(block.data());
      }
    }
    for (int t=0;t<2;++t)
      for (int j=c;j<a;++j)
        for (int i=0;i<(j<h ? c : h);++i)
          for (int s=0;s<c;++s) {
            const double x=d1[t][i+ld*j];
            for (int p=0;p<q;++p) {
              ref[t][p+q*(i+h*j)]+=2*x*full[p+q*(s+h*s)];
              ref[t][p+q*(s+h*s)]+=2*x*full[p+q*(i+h*j)];
              ref[t][p+q*(s+h*j)]-=x*full[p+q*(i+h*s)];
              ref[t][p+q*(i+h*s)]-=x*full[p+q*(s+h*j)];
            }
          }
    for (int mode : {0,1,2}) {
      Options opt;
      opt.verify=mode==2;
      opt.ozaki2=mode!=1;
      opt.moduli=opt.ozaki2 ? 20 : 0;
      if (!mode) opt.fraction=double(panel*sizeof(double))/free;
      Session session(opt);
      auto y=ref;
      if (!opt.verify) for (auto& r : y) std::fill(r.begin(),r.end(),1.);
      const auto call=[&](const YTask& item) {
        return y_density(q,h,a,full.data(),{item},{y[0].data(),y[1].data()},
                         c,{d1[0].data(),d1[1].data()},ld);
      };
      auto invalid=task;
      invalid.terms.back().l_sz++;
      if (call(invalid) || call(task)!=(mode!=0) || !enabled())
        throw std::runtime_error("Y dispatch, verification or budget fallback failed");
      for (int t=0;t<2;++t)
        for (size_t i=0;i<panel;++i)
          if (!std::isfinite(y[t][i]) ||
              std::abs(y[t][i]-(mode ? ref[t][i] : 1.))>(mode==1 ? 1.e-11 : 0.))
            throw std::runtime_error("Y density mismatch");
    }
  }
  // Nonzero CI sources, nonsymmetric ordered links, odd row count and two
  // different induced Hamiltonians. No assumption of a symmetric density.
  {
    const int n=7, p=n*n, q=n*(n+1)/2, rows=1031, states=3, m=rows*states;
    const double lambda=0.375;
    const Array weights{0.2,0.5,0.3}, shifts=values(states);
    const auto h1=values(q), h2=values(q*q);
    std::vector<Array> pairs, refs, z, a, b;
    for (int s=0;s<states;++s) {
      pairs.push_back(values(rows*q));
      refs.push_back(values(rows));
    }
    std::vector<uint64_t> offsets(1);
    std::vector<uint32_t> columns;
    for (int i=0;i<rows*p;++i) {
      for (int j=0;j<i%4;++j) columns.push_back((7*i+13*j)%rows);
      offsets.push_back(columns.size());
    }
    const auto links=values(columns.size());
    auto get=[&](int k,int r,const double* in) {
      double y=0.;
      const int index=k*rows+r;
      for (size_t j=offsets[index];j<offsets[index+1];++j) y+=links[j]*in[columns[j]];
      return y;
    };
    Array gram(2*p*(q+1)), sigma(2*m);
    for (int t=0;t<2;++t) {
      z.push_back(values(m));
      a.push_back(values(q));
      b.push_back(values(q*q));
      for (int s=0;s<states;++s) {
        const double* in=z[t].data()+s*rows;
        Array packed(rows*q), w(rows*q);
        double* out=sigma.data()+t*m+s*rows;
        for (int i=0;i<rows;++i) {
          out[i]=shifts[s]*in[i];
          for (int k=0;k<p;++k) {
            const double e=get(k,i,in);
            const int l=k%n,j=k/n,u=std::max(l,j);
            packed[(u*(u+1)/2+std::min(l,j))*rows+i]+=e;
            for (int r=0;r<=q;++r)
              gram[t*p*(q+1)+r*p+k]+=weights[s]*e*(r==q ? refs[s][i] : pairs[s][r*rows+i]);
          }
        }
        for (int i=0;i<rows;++i)
          for (int k=0;k<q;++k) {
            const double x=packed[k*rows+i], y=lambda*pairs[s][k*rows+i];
            out[i]+=h1[k]*x+a[t][k]*y;
            for (int j=0;j<q;++j)
              w[j*rows+i]+=0.5*(h2[j*q+k]*x+b[t][j*q+k]*y);
          }
        for (int i=0;i<rows;++i) {
          for (int k=0;k<p;++k) {
            const int l=k%n,j=k/n,u=std::max(l,j);
            out[i]+=get(k,i,w.data()+(u*(u+1)/2+std::min(l,j))*rows);
          }
          out[i]/=lambda*lambda;
        }
      }
    }
    Options opt;
    opt.min_flops=0.;
    Session session(opt);
    ZCI action;
    for (int nt : {2,1,2}) {
      std::vector<const double*> in, first, second;
      for (int i=0;i<nt;++i) {
        in.push_back(z[i].data());
        first.push_back(a[i].data());
        second.push_back(b[i].data());
      }
      Array g, sum;
      if (!action.trial(n,rows,weights,offsets,columns,links,pairs,refs,in,h1.data(),h2.data(),g) ||
          g.size()!=size_t(nt*p*(q+1)) || !action.compare("z_ci_trial",g.data(),gram.data(),g.size()) ||
          !action.finish(first,second,shifts,lambda,sum) || sum.size()!=size_t(nt*m) ||
          !action.compare("z_ci_image",sum.data(),sigma.data(),sum.size()))
        throw std::runtime_error("Z CI density or Hamiltonian action mismatch");
    }
  }
  // CI derivative. Each synthetic projection column selects a single
  // normal-ordered double excitation. Check the sparse reference directly,
  // including Fock accumulation and the reverse-index direct4 adjoint.
  // Cross a partial and a complete band of 32, use both bounded and full
  // slabs, and repeat the same shape with different weights in the arena.
  auto check_projection=[&](int n,int rows,int slab,int width,bool mixed) {
    const int p=n*n, pairs=p*(p+1)/2;
    const auto first=values(rows*p), second=values(rows*p), ket=values(rows);
    std::vector<uint64_t> offsets(1);
    std::vector<uint32_t> columns;
    for (int i=0;i<rows*p;++i) {
      for (int j=0;j<i%4;++j) columns.push_back((11*i+3*j)%rows);
      offsets.push_back(columns.size());
    }
    const auto val=values(columns.size());
    auto apply=[&](int u,int r,const double* src) {
      double sum=0.;
      const int a=u*rows+r;
      for (size_t k=offsets[a];k<offsets[a+1];++k) sum+=val[k]*src[columns[k]];
      return sum;
    };
    auto excite=[&](const Array& panel,int i,int j,int r) {
      const double v=apply(j,r,panel.data()+rows*i);
      return i%n==j/n ? v-panel[rows*(j%n+n*(i/n))+r] : v;
    };
    Options options;
    options.ozaki2=mixed;
    options.moduli=mixed ? 20 : 0;
    Session session(options);
    // Keep D/F in a single immutable span across targets. The two
    // targets use separate projection objects and different right sides.
    Array df(first);
    df.insert(df.end(),second.begin(),second.end());
    std::shared_ptr<const CIProjectionInputs> lease;
    CIProjection proj;
    if (proj.attach(n,rows,slab,4096,offsets,columns,val) ||
        !proj.attach(n,rows,slab,0,offsets,columns,val,false,&lease,&df))
      throw std::runtime_error("CI projection budget or setup failed");
    CIProjection other;
    auto* saved=lease.get();
    if (!other.attach(n,rows,slab,0,offsets,columns,val,true,&lease,&df) ||
        (saved && lease.get()!=saved))
      throw std::runtime_error("CI projection input lease failed");
    for (int states : {2,1,5,2}) {
      const bool direct=states==2;
      const int panels=states+int(direct);
      Array weights=values(states*(1+p)), ref(rows*states+(direct ? p : 0));
      Array product(rows*p*panels);
      for (int s=0;s<states;++s)
        for (int r=0;r<rows;++r) {
          ref[s*rows+r]+=weights[s]*ket[r];
          for (int i=0;i<p;++i)
            ref[s*rows+r]+=weights[states+s*p+i]*first[i*rows+r];
        }
      auto column=[&](const Array& a,int size,int j,int s,double* out) {
        const int i=(j+3*s)%(j+1);
        const double scale=0.5+s*0.125;
        weights.resize(weights.size()+size);
        weights[weights.size()-size+j*(j+1)/2+i]=scale;
        for (int r=0;r<rows;++r) out[r]+=scale*excite(a,i,j,r);
      };
      for (int pass=0;pass<=int(direct);++pass) {
        const auto& panel=pass ? second : first;
        for (int s=0;s<(pass ? 1 : states);++s)
          column(panel,pairs,p-1,s,ref.data()+s*rows);
        for (int j=0;j<p;++j) {
          const int end=std::min(p,(j/width+1)*width);
          for (int s=0;s<(pass ? 1 : panels);++s)
            column(panel,end*(end+1)/2,j,s,product.data()+(j*panels+s)*rows);
        }
      }
      for (int s=0;s<states;++s)
        for (int i=0;i<p;++i)
          for (int r=0;r<rows;++r)
            ref[s*rows+r]+=apply(i,r,product.data()+(i*panels+s)*rows);
      if (direct)
        for (int q=0;q<p;++q)
          for (int i=0;i<p;++i) {
            const int k=(i/n+n*(i%n))*panels+states;
            for (int r=0;r<rows;++r)
              ref[states*rows+q]+=excite(first,std::min(i,q),std::max(i,q),r)*product[k*rows+r];
          }
      Array out;
      auto evaluate=[&](CIProjection& target, bool resident) {
        const double* d=resident ? df.data() : first.data();
        const double* f=resident ? df.data()+first.size() : second.data();
        return target.project(states,width,direct,ket.data(),d,direct ? f : nullptr,weights,out);
      };
      if (!evaluate(proj,true) || !proj.compare(out,ref) ||
          !evaluate(other,direct) || !other.compare(out,ref)) throw std::runtime_error("CI projection mismatch");
      const auto valid=out;
      weights.pop_back();
      if (evaluate(proj,true) || out!=valid) throw std::runtime_error("CI projection layout rejection failed");
    }
  };
  check_projection(6,3653,509,7,false);
  check_projection(8,2053,2053,7,true);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
