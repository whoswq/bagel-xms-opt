// SPDX-License-Identifier: GPL-3.0-or-later
// c++ -std=c++17 -O3 -fopenmp -I. -I"$BUILD_DIR" tools/ccbench/wide_compact_check.cc -lblas
#include <src/cc/wide_compact.h>
#include <src/cc/host.h>
#include <iostream>
#include <random>

namespace {
using namespace bagel::cc;
using Vec=std::vector<double>;

// Exercise both the striped host fallback and delegated operations.
struct Engine : wide::Engine {
  Host* dense=nullptr;
  bool alias=false;
  bool ladder(const wide::Data&,const double* tau,double* out) override {
    alias=tau==out;
    if (!dense) return false;
    dense->ladder(out,tau);
    return true;
  }
  bool mixed(const wide::Data& d,const double* t1,const double* tau,
             double* z,double* p,double* q) override {
    if (!dense) return false;
    const auto o=d.o,v=d.v;
    const double* ovvv=dense->g+dense->l.ovvv;
    dense->batch('N','N',o*o,v,v*v,1.,tau,ovvv,0.,z,o,0,v*v*v);
    dense->gemm('N','T',o*v*v,o,v,1.,ovvv,t1,0.,p);
    dense->batch('N','N',o,v*v,v,1.,t1,ovvv,0.,q,o,0,v*v*v);
    return true;
  }
  void gemm(char a,char b,size_t m,size_t n,size_t k,double scale,
            const double* x,const double* y,double beta,double* out,
            size_t lda=0,size_t ldb=0,size_t ldc=0) override {
    stats.flops+=2.*m*n*k;
    wide::Engine::gemm(a,b,m,n,k,scale,x,y,beta,out,lda,ldb,ldc);
  }
};

double check(size_t o,size_t v) {
  const Layout l(o,v,11);
  std::mt19937 rng(197*o+v);
  auto random=[&](size_t n) {
    Vec a(n);
    for (auto& value:a) value=std::uniform_real_distribution<double>(-.1,.1)(rng);
    return a;
  };
  auto symmetric=[&](size_t n) {
    Vec a=random(n*n*l.q);
    for (size_t i=1;i<n;++i) for (size_t j=0;j<i;++j)
      std::copy_n(a.data()+(i*n+j)*l.q,l.q,a.data()+(j*n+i)*l.q);
    return a;
  };
  const Vec oo=symmetric(o),ov=random(l.x*l.q),vv=symmetric(v);
  auto g=random(l.count),t=random(l.n);
  for (size_t i=0;i<o;++i) for (size_t j=0;j<o;++j)
    for (size_t a=0;a<v;++a) for (size_t b=0;b<v;++b)
      if (i*v+a>j*v+b) t[l.x+((i*o+j)*v+a)*v+b]=t[l.x+((j*o+i)*v+b)*v+a];
  auto gram=[&](size_t offset,const Vec& a,const Vec& b) {
    const size_t m=a.size()/l.q,n=b.size()/l.q;
    dgemm_("T","N",n,m,l.q,1.,b.data(),l.q,a.data(),l.q,0.,g.data()+offset,n);
  };
  std::copy(vv.begin(),vv.end(),g.begin()+l.vv);
  gram(l.oooo,oo,oo); gram(l.ovoo,ov,oo); gram(l.ovov,ov,ov);
  gram(l.oovv,oo,vv); gram(l.ovvv,ov,vv);
  const double* a=g.data();
  wide::Data d{o,v,l.q,1,a,a+l.oooo,a+l.ovoo,a+l.ovov,a+l.oovv,a+l.fov,a+l.foo,a+l.fvv,
               oo.data(),ov.data(),vv.data()};
  Vec compact(pairs(o)*pairs(v));
  for (size_t i=0;i<o;++i) for (size_t j=0;j<=i;++j)
    for (size_t b=0;b<v;++b) for (size_t c=0;c<=b;++c)
      compact[(pairs(i)+j)*pairs(v)+pairs(b)+c]=d.oovv[((i*o+j)*v+b)*v+c];
  const LadderPlan plan(l,size_t(-1));
  Vec ladder(plan.words),reference(l.n),out(l.n),full(residual_size(o,v));
  Vec work(wide::compact_size(o,v));
  const double poison=std::numeric_limits<double>::quiet_NaN();
  Host B{l,a,plan,ladder.data()};
  prepare_ladder(B,l,a+l.vv,B.work);
  residual(B,o,v,t.data(),t.data()+l.x,d.oooo,d.ovoo,d.ovov,d.oovv,a+l.ovvv,
           d.fov,d.foo,d.fvv,reference.data(),reference.data()+l.x,full.data());
  double worst=0;
  auto compare=[&]() {
    for (size_t i=0;i<out.size();++i) {
      const double err=std::abs(reference[i]-out[i]);
      if (!std::isfinite(err)) throw std::runtime_error("Nonfinite compact residual");
      worst=std::max(worst,err);
    }
  };
  for (size_t tile:{1,3,8}) {
    Engine e;
    d.tile=tile;
    d.oovv=a+l.oovv;
    d.oovv_packed=false;
    e.dense=tile==3 ? &B : nullptr;
    wide::residual_wide(e,d,t.data(),out.data(),full.data());
    compare();
    const double flops=e.stats.flops;
    for (bool compressed:{false,true}) {
      d.oovv=compressed ? compact.data() : a+l.oovv;
      d.oovv_packed=compressed;
      e.stats.flops=0.;
      e.alias=false;
      std::fill(work.begin(),work.end(),poison);
      std::fill(out.begin(),out.end(),poison);
      wide::residual_compact(e,d,t.data(),out.data(),work.data());
      if (!e.alias || (compressed ? e.stats.flops>flops : e.stats.flops!=flops))
        throw std::runtime_error("Unexpected ladder layout or GEMM count");
      compare();
    }
  }
  std::cout<<"CC_COMPACT_CHECK o="<<o<<" v="<<v<<" words="<<work.size()
           <<" full_words="<<full.size()<<" max_abs="<<worst<<std::endl;
  return worst;
}
}

int main() {
  const size_t o=64,v=512,n=o*o*v*v;
  if (wide::compact_size(o,v)<2*n || wide::compact_size(o,v)>=3*n)
    throw std::runtime_error("Invalid compact workspace capacity");
  double worst=0.;
  for (auto [i,a]:{std::pair{1,1},{1,7},{7,1},{2,39},{3,6},{6,5},
                   {5,17},{7,37},{9,19},{16,32}})
    worst=std::max(worst,check(i,a));
  return worst>1.e-11;
}
