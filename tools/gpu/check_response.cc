// SPDX-License-Identifier: GPL-3.0-or-later
// Compare fused and precontracted Z actions against the original FP64 DF action.
#include <src/util/math/cas_response.h>
#include <src/grad/y_density.h>
#include <src/grad/z_ci.h>
#include <src/ci/fci/csf_rdm4.h>
#include <map>
#include <src/grad/ci_projection.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
// Use sparse vectors so the reference touches just their occupied columns.
// E_ij^T=E_ji supplies those columns directly from the original ordered CSR.
// Neither the reverse graph nor the GPU's symmetric projection is used.
void check_streamed(const char* path) {
  using namespace bagel::cas_response;
  using Array=std::vector<double>;
  using Sparse=std::map<int,Array>;
  uint64_t header[7];
  bagel::csf_rdm4::Reader file(path);
  file.read(header,7);
  if (header[1]<2 || header[1]>14 || header[5]<16 || header[5]>(1u<<22))
    throw std::runtime_error("unsupported streamed test table");
  const auto table=bagel::csf_rdm4::load(path,header[1],header[2],header[3],header[4]);
  const auto& ex=table->excitations();
  constexpr int states=3;
  const int n=table->norb(),r=table->ncsf(),p=n*n,q=n*(n+1)/2,m=states*r,g=p*(q+1);
  if (m*q<65536) throw std::runtime_error("test table too small for Z CI admission");
  const auto pair=[&](int k) {
    const int a=std::max(k%n,k/n);
    return a*(a+1)/2+std::min(k%n,k/n);
  };
  const auto project=[&](const double* v) {
    Sparse result;
    for (int i=0;i<r;++i) if (v[i]!=0.) {
      for (int k=0;k<p;++k) {
        const size_t row=i+size_t(r)*(k/n+n*(k%n));
        for (size_t j=ex.offsets[row];j<ex.offsets[row+1];++j) {
          auto& y=result[ex.columns[j]];
          if (y.empty()) y.resize(p+q);
          y[k]+=v[i]*ex.values[j];
          y[p+pair(k)]+=v[i]*ex.values[j];
        }
      }
    }
    return result;
  };
  const auto apply=[&](const Sparse& v,const Array& h,const Array& two,double factor,double* out) {
    for (const auto& item:v) {
      const int i=item.first;
      const double* packed=item.second.data()+p;
      for (int a=0;a<q;++a) out[i]+=factor*packed[a]*h[a];
      for (int k=0;k<p;++k) {
        double u=0.;
        for (int a=0;a<q;++a) u+=packed[a]*two[a+q*pair(k)];
        const size_t row=i+size_t(r)*k;
        for (size_t j=ex.offsets[row];j<ex.offsets[row+1];++j)
          out[ex.columns[j]]+=.5*factor*u*ex.values[j];
      }
    }
  };
  std::mt19937 gen(271828);
  std::uniform_real_distribution<double> dist(-.2,.2);
  const auto values=[&](int count) {
    Array v(count);
    for (double& x:v) x=dist(gen);
    return v;
  };
  const Array weights{.2,.5,.3},shifts=values(states),h=values(q),v=values(q*q);
  const double lambda=1.25;
  const bool on_demand=size_t(m)>size_t(INT_MAX)/(p+q+2);
  std::vector<Array> refs(states),pairs(on_demand ? 0 : states),z(2),a(2),b(2);
  Array expected(2*g),sigma(2*m),one(p),gram(p*p);
  for (int t=0;t<2;++t) {
    z[t].resize(m);
    a[t]=values(q);
    b[t]=values(q*q);
  }
  for (int s=0;s<states;++s) {
    refs[s].resize(r);
    for (int j=0;j<5;++j) refs[s][(s+j*(r/5))%r]=dist(gen);
    const auto c=project(refs[s].data());
    if (!on_demand) {
      pairs[s].resize(size_t(q)*r);
      for (const auto& item:c)
        for (int k=0;k<q;++k) pairs[s][item.first+k*r]=item.second[p+k];
    }
    for (int t=0;t<2;++t) {
      double* trial=z[t].data()+s*r;
      for (int j=0;j<5;++j) trial[(s+j*(r/5))%r]=dist(gen);
      trial[r-1-s]=dist(gen);
      // Include a direct excitation of an occupied coefficient, so the
      // off-diagonal transition density is sensitive to orbital ordering.
      if (!c.empty()) trial[c.rbegin()->first]+=dist(gen);
      const auto d=project(trial);
      for (const auto& item:d) {
        const int i=item.first;
        const auto found=c.find(i);
        for (int k=0;k<p;++k) {
          const double u=weights[s]*item.second[k];
          expected[t*g+q*p+k]+=u*refs[s][i];
          if (!t) one[k]+=u*refs[s][i];
          if (found==c.end()) continue;
          for (int j=0;j<q;++j) expected[t*g+j*p+k]+=u*found->second[p+j];
          if (!t) for (int j=0;j<p;++j) gram[j+k*p]+=u*found->second[j];
        }
      }
      double* out=sigma.data()+t*m+s*r;
      apply(d,h,v,1.,out);
      apply(c,a[t],b[t],lambda,out);
      for (int i=0;i<r;++i) out[i]=(out[i]+shifts[s]*trial[i])/(lambda*lambda);
    }
  }
  size_t free,total;
  if (cudaMemGetInfo(&free,&total)!=cudaSuccess || !free) throw std::runtime_error("no CUDA device");
  const size_t resident=8*(ex.offsets.size()+size_t(m)*(q+1+2*(q+2)))+12*ex.values.size();
  const auto trial=[&](ZCI& action,int count,const Array& links,Array& out,bool density_only=false) {
    std::vector<const double*> in;
    for (int t=0;t<count;++t) in.push_back(z[t].data());
    return action.trial(n,r,weights,ex.offsets,ex.columns,links,pairs,refs,in,
                        density_only ? nullptr : h.data(),density_only ? nullptr : v.data(),out);
  };
  for (int mode=0;mode<(on_demand ? 2 : 3);++mode) {
    Options opt;
    opt.min_flops=0.;
    opt.fraction=mode!=1 ? 65536./free : std::min(.75,1.5*resident/free);
    opt.automatic_streamed_ci=mode==2;
    if (mode==2) pairs.clear();
    Session session(opt);
    ZCI action;
    Array out;
    if (!mode) {
      if (trial(action,1,ex.values,out) || !enabled()) throw std::runtime_error("streamed CI budget");
      continue;
    }
    if (mode==1 && ex.values.size()<(1u<<20)) {
      Array corrupt=ex.values;
      corrupt.back()+=.01;
      ZCI wrong;
      if (trial(wrong,1,corrupt,out) || !enabled()) throw std::runtime_error("incompatible GUGA graph");
    }
    for (int count:{2,1}) {
      std::vector<const double*> ha,va;
      for (int t=0;t<count;++t) {
        ha.push_back(a[t].data());
        va.push_back(b[t].data());
      }
      Array pending_one,pending_gram;
      if (!trial(action,count,ex.values,out) || !action.streamed() ||
          (count==2 && action.ordered_rdms(z[0].data(),weights,pending_one,pending_gram)) ||
          !action.compare("z_ci_trial",out.data(),expected.data(),count*g) ||
          !action.finish(ha,va,shifts,lambda,out) ||
          !action.compare("z_ci_image",out.data(),sigma.data(),count*m))
        throw std::runtime_error("streamed Z Hessian action");
    }
    Array got_one;
    if (!trial(action,1,ex.values,out,true) || !action.compare("z_ci_trial",out.data(),expected.data(),g) ||
        !action.ordered_rdms(z[0].data(),weights,got_one,out) ||
        !action.compare("z_ci_ordered",got_one.data(),one.data(),p) ||
        !action.compare("z_ci_ordered",out.data(),gram.data(),p*p))
      throw std::runtime_error("streamed Z ordered densities");
  }
}
} // namespace

int main(int argc,char** argv) try {
  if (argc==2) {
    check_streamed(argv[1]);
    return 0;
  }
  if (argc!=1) throw std::runtime_error("Usage: check_response [TABLE.bgcsf]");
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
  // The Z phase may borrow idle space under automatic management only.
  // Neither the enlarged allowance nor its scratch survives the lease.
  for (bool automatic : {false,true}) {
    Options opt;
    opt.fraction=double(8*1024*1024)/free;
    opt.ozaki2=true;
    opt.automatic_z=automatic;
    Session session(opt);
    const size_t count=2u<<20;
    if (!enabled() || fits(count)) throw std::runtime_error("initial Z budget");
    {
      ZWorkspace workspace;
      workspace.prepare(513,137,23);
      if (fits(count)!=automatic) throw std::runtime_error("automatic Z budget");
    }
    if (fits(count)) throw std::runtime_error("Z budget not restored");
  }
  // A long-lived outer input can be promoted inside a temporary CI lease.
  // Its bytes stay charged until the owner dies. They must never increase
  // the allowance available to later targets.
  {
    Options opt;
    opt.fraction=65536./free;
    opt.min_flops=0.;
    opt.automatic_streamed_ci=true;
    Session session(opt);
    Array left(512*64,1.),right(64,1.),out(512);
    {
      Immutable outer(left.data(),left.size());
      {
        ZWorkspace inner;
        inner.prepare_streamed(0,2*left.size());
        if (!try_gemm('N','N',512,1,64,1.,left.data(),512,right.data(),64,0.,out.data(),512,"z_lease"))
          throw std::runtime_error("CI workspace promotion failed");
      }
      if (fits(1)) throw std::runtime_error("promoted input was not charged");
      const auto t=phase_budget(Phase::T,8*left.size()+4096);
      const auto l=phase_budget(Phase::Lambda,8*left.size());
      const auto b=phase_budget(Phase::LambdaBatch);
      const auto z=phase_budget(Phase::Z);
      if (t.available!=4096 || t.single!=4096 || l.available || l.single ||
          b.single<b.available || !b.available || z.available || z.single || fits(1))
        throw std::runtime_error("phase allowance leaked");
    }
    if (!fits(16) || fits(left.size())) throw std::runtime_error("CI workspace allowance leaked");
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
    auto apply = [&](bool compare_widths=false) {
      for (int nrhs : {2,1}) {
        auto trial=values(a*h*nrhs), out=values(a*h*nrhs);
        auto split=out;
        if (!orbital_df(q,a,h,nrhs,fdj.data(),df.data(),trial.data(),out.data()) || !enabled())
          throw std::runtime_error("precontracted Z action or fallback failed");
        if (compare_widths && nrhs==2) {
          for (int b=0;b<nrhs;++b)
            if (!orbital_df(q,a,h,1,fdj.data(),df.data(),trial.data()+b*a*h,split.data()+b*a*h) || !enabled())
              throw std::runtime_error("single-direction Z action failed");
          // Both widths use the same products and the same reduction tree.
          if (out!=split) throw std::runtime_error("Z pair kernel changed the reduction order");
        }
      }
    };
    {
      Immutable right(df.data(),df.size());
      for (int i=0;i<2;++i) {
        fdj[0]+=1.;
        Immutable left(fdj.data(),fdj.size());
        // On a constrained device the original two GEMMs can use different
        // tilings for one and two directions. Only require bitwise parity
        // with room for the full precontraction and trial workspace.
        const size_t pairs=size_t(a)*(a+1)/2;
        const size_t panel=size_t(q)*(h*h+std::min<size_t>(pairs,4096));
        const size_t scratch=size_t(q)*h*(a+4*h)+4*a*h;
        apply(i==0 && fits(pairs*h*h+std::max(panel,scratch)));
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
  // A full occupied-pair host check would need more than 256 MiB.
  // With halfj(Q,i,mu) = w(Q) delta(i,mu), evaluate the reference using
  // one occupied matrix, then restore the auxiliary factor for each slice.
  // Keep the exact integer case and exercise rounded split-K products too.
  for (bool fractional : {false,true}) {
    const int q=1451, c=61, a=3, h=c+a, nb=h+3;
    const size_t rows=size_t(q)*h;
    Array half(rows*nb), trial(nb*h), d1(a*a), d2(a*a*a*a);
    auto w=[](int k) { return k%3-1; };
    double scale=0.;
    for (int k=0;k<q;++k) {
      scale+=2.*w(k)*w(k);
      for (int i=0;i<h;++i) half[k+q*i+rows*i]=w(k);
    }
    for (int k=0;k<nb*h;++k) trial[k]=fractional ? std::sin(.2*k) : (k%7)-3;
    for (int k=0;k<a*a;++k) d1[k]=(k%a==k/a ? 2. : -1.);
    for (int k=0;k<a*a*a*a;++k) d2[k]=(k%5)-2;
    auto f=[&](int i,int j) { return trial[i+nb*j]+trial[j+nb*i]; };
    double closed=0., active=0.;
    for (int i=0;i<c;++i) closed+=f(i,i);
    for (int k=0;k<a*a;++k) active+=f(c+k%a,c+k/a)*d1[k];
    Array ref(nb*h), aa(q*a*a), ca(q*c*a), tr(q);
    for (int j=0;j<c;++j)
      for (int i=0;i<c;++i)
        ref[i+nb*j]=scale*(-2.*f(i,j)+(i==j ? 4.*closed+2.*active : 0.));
    for (int j=0;j<a;++j) {
      for (int i=0;i<c;++i) {
        double v=0.;
        for (int k=0;k<a;++k) v-=f(i,c+k)*d1[j+a*k];
        ref[i+nb*(c+j)]=ref[c+j+nb*i]=scale*v;
      }
      for (int i=0;i<a;++i) {
        double v=2.*d1[i+a*j]*closed;
        for (int k=0;k<a*a;++k) v+=f(c+k%a,c+k/a)*d2[k+a*a*(i+a*j)];
        ref[c+i+nb*(c+j)]=scale*v;
      }
    }
    for (int k=0;k<q;++k) {
      tr[k]=w(k)*closed;
      for (int j=0;j<a;++j) {
        for (int i=0;i<a;++i) aa[k+q*(i+a*j)]=w(k)*f(c+i,c+j);
        for (int i=0;i<c;++i) ca[k+q*(i+c*j)]=w(k)*f(i,c+j);
      }
    }
    for (int mode : {0,1,2}) {
      Options opt;
      opt.verify=mode==2;
      if (!mode) opt.fraction=double(8*1024*1024)/free;
      Session session(opt);
      Immutable registered(half.data(),half.size());
      int checks=0;
      auto check=[&](double* out,double* ra,double* rt,double* rc) {
        ++checks;
        std::copy(ref.begin(),ref.end(),out);
        if (!ra) return;
        std::copy(aa.begin(),aa.end(),ra);
        std::copy(tr.begin(),tr.end(),rt);
        std::copy(ca.begin(),ca.end(),rc);
      };
      const auto same=[&](const Array& actual,const Array& expected) {
        if (!fractional) return actual==expected;
        double dd=0.,rr=0.;
        for (size_t i=0;i<actual.size();++i) {
          const double d=actual[i]-expected[i];
          dd+=d*d;
          rr+=expected[i]*expected[i];
        }
        return std::isfinite(dd) && dd<=1.e-22*std::max(1.,rr);
      };
      for (bool slices : {true,false,true}) {
        Array out(nb*h), oa(aa.size()), ot(q), oc(ca.size());
        const bool done=orbital_fullz(q,nb,c,a,false,half.data(),trial.data(),d1.data(),d2.data(),
              out.data(),slices ? oa.data() : nullptr,ot.data(),oc.data(),check);
        if (done!=(mode!=0) || !enabled() || (done && (!same(out,ref) ||
            (slices && (!same(oa,aa) || !same(ot,tr) || !same(oc,ca))))))
          throw std::runtime_error("large occupied-pair Z image, slices or budget mismatch");
      }
      if (checks!=(opt.verify ? 3 : 0)) throw std::runtime_error("Z image verification count");
    }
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
  // different induced Hamiltonians. Include both the library-only path
  // and a narrow Gram with a partial final chunk in the split trial.
  const auto check_z_ci=[&](int rows,int states) {
    const int n=7, p=n*n, q=n*(n+1)/2, m=rows*states;
    const double lambda=0.375;
    const Array weights=states==3 ? Array{0.2,0.5,0.3} : Array(states,1./states);
    const Array shifts=values(states);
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
    opt.verify=states==2;
    Session session(opt);
    ZCI action;
    for (int nt : {2,1,2,1}) {
      std::vector<const double*> in, first, second;
      for (int i=0;i<nt;++i) {
        in.push_back(z[i].data());
        first.push_back(a[i].data());
        second.push_back(b[i].data());
      }
      Array g, sum;
      if (!action.trial(n,rows,weights,offsets,columns,links,pairs,refs,in,h1.data(),h2.data(),g) ||
          g.size()!=size_t(nt*p*(q+1)) || !action.compare("z_ci_trial",g.data(),gram.data(),g.size()))
        throw std::runtime_error("Z CI density mismatch");
      if (!action.checking()) {
        // Overwrite the complete ordered/packed workspace before finish(),
        // just as an orbital product can do while the last HZ is queued.
        Array panel(size_t(m)*(p+q),1.), right(p+q,1.), product(m);
        if (!try_gemm('N','N',m,1,p+q,1.,panel.data(),m,right.data(),p+q,0.,
                      product.data(),m,"z_ci_scratch") || product!=Array(m,p+q))
          throw std::runtime_error("Z CI orbital scratch reuse failed");
      }
      if (!action.finish(first,second,shifts,lambda,sum) || sum.size()!=size_t(nt*m) ||
          !action.compare("z_ci_image",sum.data(),sigma.data(),sum.size()))
        throw std::runtime_error("Z CI Hamiltonian action mismatch");
    }
  };
  for (int rows : {1031,8191}) check_z_ci(rows,3);
  const auto saved_rng=rng;
  for (int states : {1,2,4,5}) check_z_ci(2401/states,states);
  rng=saved_rng;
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
    // Recompute rather than lend D/F to the bounded-row projection.
    // The independent CSR is deliberately not symmetric. Split outer
    // and inner tiles at different rows to exercise cross-tile gathers.
    CIProjection streamed;
    const int inner=mixed ? 2048 : 337, outer=mixed ? 4101 : 911;
    if (streamed.attach(n,rows,inner,4096,offsets,columns,val,false,nullptr,nullptr,outer) ||
        !streamed.attach(n,rows,inner,0,offsets,columns,val,false,nullptr,nullptr,outer))
      throw std::runtime_error("CI row budget or setup failed");
    auto fock=values(p);
    Array d(rows*p),f(rows*p),weighted(rows);
    for (int i=0;i<p;++i)
      for (int r=0;r<rows;++r) {
        d[i*rows+r]=apply(i,r,ket.data());
        weighted[r]+=fock[i]*d[i*rows+r];
      }
    for (int i=0;i<p;++i)
      for (int r=0;r<rows;++r) {
        f[i*rows+r]=apply(i,r,weighted.data());
        for (int j=0;j<n;++j)
          f[i*rows+r]-=fock[i/n+n*j]*d[(i%n+n*j)*rows+r];
      }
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
      Array complete;
      if (!proj.project(states,width,direct,ket.data(),d.data(),direct ? f.data() : nullptr,weights,complete) ||
          !streamed.project_rows(states,width,direct,ket.data(),direct ? fock.data() : nullptr,weights,out) ||
          !streamed.compare(out,complete))
        throw std::runtime_error("CI row projection mismatch");
      const auto valid=out;
      weights.pop_back();
      if (evaluate(proj,true) ||
          streamed.project_rows(states,width,direct,ket.data(),direct ? fock.data() : nullptr,weights,out) ||
          out!=valid) throw std::runtime_error("CI projection layout rejection failed");
    }
  };
  check_projection(6,3653,509,7,false);
  check_projection(8,2053,2053,7,true);
  // Several compact product slabs, a short tail and cross-slab CSR
  // dependencies. Both accepted and rejected mixed trials use this layout.
  check_projection(8,8195,2304,7,true);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
