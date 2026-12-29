// SPDX-License-Identifier: GPL-3.0-or-later
// c++ -std=c++17 -O2 -fopenmp -I. -I"$BUILD_DIR" tools/ccbench/wide_diis_check.cc src/cc/solver.cc -llapack -lblas
// All tests use RAM. The dense reference retains all ordered ijab entries.
#include <src/cc/wide_iterate.h>
#include <numeric>
#include <random>

namespace {
using namespace bagel::cc;
using Vec=std::vector<double>;
void require(bool ok) {
  if (!ok) throw std::runtime_error("Wide CCSD DIIS test failed");
}

struct Monitor : wide::Engine {
  double expected=0.,worst=0.;
  bool reset=false,resident=false,ended=false;
  void compare(double a,double b) {
    const double error=std::abs(a-b);
    require(std::isfinite(error) && error<1.e-11);
    worst=std::max(worst,error);
  }
  bool refine(double norm,double,bool) override {
    compare(norm,expected);
    return reset;
  }
  bool device_residual() const override { return resident; }
  void end_ccsd() override { ended=true; }
};

enum class Mode { independent,shared,partial,resident };
double check(size_t o,size_t v,int depth,Mode mode) {
  const size_t x=o*v,n=x+x*x,packed=wide::history_length(o,v);
  const size_t history=2*depth*packed;
  const size_t scratch=mode==Mode::partial ? packed/2 : 2*packed+11;
  const size_t overlap=wide::history_overlap(o,v,scratch);
  require(packed==x+pairs(x) && overlap==std::min(2*packed,scratch));
  const bool share=mode!=Mode::independent;
  const double nan=std::numeric_limits<double>::quiet_NaN();
  Vec arena(share ? history+scratch-overlap+2 : 0,nan);
  if (share) arena.front()=arena.back()=123.;
  const int finish=3*depth+5;
  Options opt{finish,depth,1.e-10,1.e-8,0,0,1.,0,false,0,0,{}};
  Monitor engine;
  engine.resident=mode==Mode::resident;
  std::mt19937 rng(37*o+v);
  std::uniform_real_distribution<double> dist(-.01,.01);
  Vec eps(o+v),ovov(x*x),den(n),t(n,nan),r(n,nan),ref(n),noise(n);
  for (size_t i=0;i<o;++i) eps[i]=-1.-i/16.;
  for (size_t a=0;a<v;++a) eps[o+a]=.5+a/128.;
  for (size_t i=0;i<x;++i) {
    den[i]=eps[i/v]-eps[o+i%v];
    for (size_t j=0;j<=i;++j) ovov[i*x+j]=ovov[j*x+i]=dist(rng);
  }
  auto index=[&](size_t ia,size_t jb) {
    return x+((ia/v*o+jb/v)*v+ia%v)*v+jb%v;
  };
  for (size_t ia=0;ia<x;++ia) for (size_t jb=0;jb<x;++jb) {
    const size_t k=index(ia,jb);
    den[k]=den[ia]+den[jb];
    ref[k]=ovov[ia*x+jb]/den[k];
  }
  wide::Data d{};
  d.o=o; d.v=v; d.ovov=ovov.data(); d.eps=eps.data();
  std::vector<Vec> errors(depth,Vec(n)),candidates(depth,Vec(n));
  Vec gram(depth*depth),weights(depth);
  int step=0,count=0;
  // Independent full-vector norm and Gram. Recompute all entries at
  // every step, including ones which survive a circular replacement.
  auto residual=[&](wide::Engine&,const wide::Data&,const double* current,double* rhs) {
    ++step;
    for (size_t i=0;i<n;++i) engine.compare(current[i],ref[i]);
    if (share && !engine.resident)
      std::fill_n(arena.data()+1+history-overlap,scratch,nan);
    for (size_t ia=0;ia<x;++ia) {
      noise[ia]=dist(rng);
      for (size_t jb=0;jb<=ia;++jb) noise[index(ia,jb)]=noise[index(jb,ia)]=dist(rng);
    }
    const int slot=count%depth,used=std::min(count+1,depth);
    for (size_t i=0;i<n;++i) {
      rhs[i]=den[i]*(ref[i]+(step>=finish-1 ? 0. : noise[i]));
      candidates[slot][i]=rhs[i]/den[i];
      errors[slot][i]=candidates[slot][i]-ref[i];
    }
    for (int i=0;i<used;++i) for (int j=0;j<used;++j)
      gram[i*depth+j]=std::inner_product(errors[i].begin(),errors[i].end(),errors[j].begin(),0.);
    engine.expected=std::sqrt(gram[slot*depth+slot]);
    engine.reset=step==depth+2;
    if (engine.reset) { count=0; return; }
    if (step>=finish-1) return;
    diis(used,slot,depth,gram.data(),weights.data());
    std::fill(ref.begin(),ref.end(),0.);
    for (int j=0;j<used;++j)
      for (size_t i=0;i<n;++i) ref[i]+=weights[j]*candidates[j][i];
    ++count;
  };
  Solution sol;
  wide::iterate_wide(engine,d,opt,t.data(),r.data(),history,"",sol,residual,
                     share ? arena.data()+1 : nullptr);
  require(engine.ended && sol.iterations==step && step>=finish-1 && step<=finish);
  if (share) require(arena.front()==123. && arena.back()==123.);
  double corr=0.;
  for (size_t ia=0;ia<x;++ia) for (size_t jb=0;jb<x;++jb) {
    const size_t ib=ia/v*v+jb%v,ja=jb/v*v+ia%v;
    corr+=(2.*ovov[ia*x+jb]-ovov[ib*x+ja])*(ref[index(ia,jb)]+ref[ia]*ref[jb]);
  }
  engine.compare(sol.corr,corr);
  return engine.worst;
}
}

int main() {
  double worst=0.;
  for (Mode mode:{Mode::independent,Mode::shared,Mode::partial,Mode::resident}) {
    worst=std::max({worst,check(1,1,1,mode),check(1,9,3,mode),check(5,1,2,mode),
                    check(4,8,7,mode),check(5,7,16,mode),check(3,93,3,mode)});
  }
  std::cout<<"WIDE_DIIS_CHECK cases=24 mapped_bytes=0 max_error="<<worst<<std::endl;
}
