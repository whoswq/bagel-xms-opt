// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone EOM Jacobian check against the unmodified RCCSD numerator.
// c++ -std=c++17 -O2 -fopenmp -I. -I"$BUILD_DIR" tools/ccbench/eom_sigma_check.cc -lblas
#ifdef __CUDACC__
// The CUDA backend is private to this translation unit in the library.
// Instantiate it in this standalone test too, without a public test API.
#include <src/cc/cuda/solver.cu>
#endif
#include <src/cc/eom_sigma.h>
#include <src/cc/host.h>
#include <iostream>
#include <numeric>
#include <random>
#include <utility>

namespace {
using namespace bagel::cc;
using Vec=std::vector<double>;

// Exercise the one-entry-per-thread indexing on the CPU as well.
struct Entries : Host {
  static constexpr bool device=true;
};

double check(size_t o,size_t v,int mode) {
  const Layout l(o,v,7);
  const size_t minimum=4*l.I*l.P+v*(v*v+2*l.P);
  const size_t gram=l.P*l.P+std::max(l.P*l.q,4*l.I*l.P+2*v*l.P);
  const LadderPlan plan(l,mode==0 ? size_t(-1) : mode==1 ? minimum : gram,mode==2);
  if (!plan.tile) throw std::runtime_error("invalid test plan");
  if (mode==2 && !plan.gram_words) throw std::runtime_error("Gram cache not exercised");
  std::mt19937 rng(11*o+v);
  auto data=[&](size_t n) {
    Vec a(n);
    for (auto& value:a) value=std::uniform_real_distribution<double>(-.05,.05)(rng);
    return a;
  };
  auto vec=[&]() {
    Vec t=data(l.n);
    for (size_t i=0;i<o;++i) for (size_t j=0;j<o;++j)
      for (size_t a=0;a<v;++a) for (size_t b=0;b<v;++b)
        if (i*v+a>j*v+b) t[l.x+((i*o+j)*v+a)*v+b]=t[l.x+((j*o+i)*v+b)*v+a];
    return t;
  };
  // Real symmetric DF factors and general (nonzero) Fock blocks.
  const auto factors=data(pairs(o+v)*l.q);
  auto f=[&](size_t i,size_t j) { return factors.data()+packed(i,j)*l.q; };
  auto g=data(l.count);
  auto eri=[&](size_t dst,size_t p0,size_t q0,size_t r0,size_t s0) {
    for (size_t i=p0;i<(p0 ? o+v:o);++i) for (size_t j=q0;j<(q0 ? o+v:o);++j)
      for (size_t k=r0;k<(r0 ? o+v:o);++k) for (size_t m=s0;m<(s0 ? o+v:o);++m)
        g[dst++]=std::inner_product(f(i,j),f(i,j)+l.q,f(k,m),0.);
  };
  eri(l.oooo,0,0,0,0); eri(l.ovoo,0,o,0,0); eri(l.ovov,0,o,0,o);
  eri(l.oovv,0,0,o,o); eri(l.ovvv,0,o,o,o);
  for (size_t a=0;a<v;++a) for (size_t b=0;b<v;++b)
    std::copy_n(f(a+o,b+o),l.q,g.data()+l.vv+(a*v+b)*l.q);

  const Vec t=vec();
  Vec scratch(residual_size(o,v)),w(plan.words);
  Vec work(eom_sigma_size(o,v),std::numeric_limits<double>::quiet_NaN()),entries(work);
  Host B{l,g.data(),plan,w.data()};
  Entries E{B};
  if (plan.cached || plan.gram_words) prepare_ladder(B,l,g.data()+l.vv,w.data());
  Vec diag(l.x),fold(eom_fold_size(o,v)),entry_fold(fold.size());
  eom_prepare(B,l,g.data(),t.data(),work.data(),diag.data(),fold.data());
  eom_prepare(E,l,g.data(),t.data(),entries.data(),nullptr,entry_fold.data());
  double worst=0.;
#ifdef __CUDACC__
  auto handle=prepare_cuda(0);
  bagel::gpu::Buffer<> dg,dt,dw(plan.words),dr,ds(l.n),dc(work.size()),dd(l.x);
  dg.upload(g);
  dt.upload(t);
  Options options{60,7,1.e-10,1.e-8,1ul<<30,0,.9,0,true};
  Precision arithmetic(options,0);
  Device device{l,dg.p,plan,dw.p,nullptr,handle->h,arithmetic};
  if (plan.cached || plan.gram_words) prepare_ladder(device,l,dg.p+l.vv,dw.p);
  bagel::gpu::Buffer<> dfold(fold.size());
  eom_prepare(device,l,dg.p,dt.p,dc.p,dd.p,dfold.p);
  Vec gd(l.x);
  dd.download(gd.data(),l.x);
  for (size_t j=0;j<l.x;++j) {
    const double err=std::abs(gd[j]-diag[j]);
    if (!std::isfinite(err)) throw std::runtime_error("nonfinite CUDA singles diagonal");
    worst=std::max(worst,err);
  }
#endif
  for (int test=0;test<3;++test) {
    // Reuse the same T cache for independent singles, doubles and mixed R.
    Vec r=vec(),u(l.n),sigma(l.n),other(l.n),ref(l.n),y(l.n),folded(l.n);
    if (test==0) std::fill(r.begin()+l.x,r.end(),0.);
    if (test==1) std::fill(r.begin(),r.begin()+l.x,0.);
    Vec seed(l.n),seed_folded(l.n);
    if (test==0) {
      // Start with the seed so the DF shortcut cannot consume a direction
      // packed by the ordinary ladder from the very same amplitudes.
      eom_sigma(B,l,g.data(),t.data(),r.data(),seed_folded.data(),work.data(),fold.data(),true);
      eom_sigma(B,l,g.data(),t.data(),r.data(),seed.data(),work.data(),nullptr,true);
    }
    eom_sigma(B,l,g.data(),t.data(),r.data(),sigma.data(),work.data());
    eom_sigma(B,l,g.data(),t.data(),r.data(),folded.data(),work.data(),fold.data());
    eom_sigma(E,l,g.data(),t.data(),r.data(),other.data(),entries.data(),entry_fold.data(),test==0);
#ifdef __CUDACC__
    dr.upload(r);
    for (bool use_fold:{true,false}) for (bool use_seed:{true,false}) {
      if (use_seed && test!=0) continue;
      eom_sigma(device,l,dg.p,dt.p,dr.p,ds.p,dc.p,use_fold ? dfold.p:nullptr,use_seed);
      Vec gpu(l.n);
      ds.download(gpu.data(),l.n);
      double diff=0.,cpu2=0.,gpu2=0.;
      for (size_t i=0;i<l.n;++i) {
        const double z=gpu[i]-sigma[i];
        diff+=z*z;
        cpu2+=sigma[i]*sigma[i];
        gpu2+=gpu[i]*gpu[i];
      }
      const double scaled=std::sqrt(diff/std::max({1.,cpu2,gpu2}));
      std::cout<<"GPU_SIGMA trial="<<test<<" folded="<<use_fold<<" seed="<<use_seed
               <<" scaled="<<scaled<<" norm="<<std::sqrt(cpu2)<<'\n';
      if (!(scaled<=1.e-11)) throw std::runtime_error("CUDA sigma mismatch");
    }
#endif
    // At a general T, N(T+hR) is at most quartic in h. The stencil
    // [1,-8,8,-1]/(12h) with h=1/2 has no polynomial truncation error.
    for (int step:{-2,-1,1,2}) {
      for (size_t k=0;k<l.n;++k) u[k]=t[k]+0.5*step*r[k];
      const auto a=g.data();
      residual(B,o,v,u.data(),u.data()+l.x,a+l.oooo,a+l.ovoo,a+l.ovov,a+l.oovv,a+l.ovvv,
               a+l.fov,a+l.foo,a+l.fvv,y.data(),y.data()+l.x,scratch.data());
      for (size_t k=0;k<l.n;++k) ref[k]+=y[k]*(std::abs(step)==2 ? -0.5:8.)*step/6.;
    }
    for (size_t j=0;j<l.n;++j) {
      auto verify=[&](double z) {
        const double err=std::abs(ref[j]-z);
        if (!std::isfinite(err)) throw std::runtime_error("nonfinite result");
        worst=std::max(worst,err);
      };
      verify(sigma[j]); verify(other[j]); verify(folded[j]);
      if (test==0) { verify(seed[j]); verify(seed_folded[j]); }
    }
  }
  for(size_t i=0;i<std::min<size_t>(l.x,4);++i) {
    Vec r(l.n),s(l.n);
    r[i]=1.;
    eom_sigma(B,l,g.data(),t.data(),r.data(),s.data(),work.data());
    const double err=std::abs(s[i]+g[o+i%v]-g[i/v]-diag[i]);
    if (!std::isfinite(err)) throw std::runtime_error("nonfinite singles diagonal");
    worst=std::max(worst,err);
  }
  std::cout<<"EOM_SIGMA_CHECK o="<<o<<" v="<<v<<" ladder="<<plan.name()
           <<" seed_df="<<fold_detail::seed_df(l)<<" max_abs="<<worst<<'\n';
  return worst;
}
}

int main() {
  double worst=0.;
  for (int mode:{0,1})
    for (auto [o,v]:{std::pair{1,1},{1,7},{3,1},{3,6},{6,5},{16,32}})
      worst=std::max(worst,check(o,v,mode));
  worst=std::max(worst,check(16,32,2));
#ifdef __CUDACC__
  worst=std::max(worst,check(8,70,2));
#endif
  return worst>1.e-11;
}
