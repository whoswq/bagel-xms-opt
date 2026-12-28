// SPDX-License-Identifier: GPL-3.0-or-later
// Compare the fused spherical derivative against the unscreened CPU Rys
// engine for every supported angular triple, including general contractions.
#include <src/integral/cuda/df_gradient.h>
#include <src/integral/rys/gradbatch.h>
#ifdef HAVE_MKL_H
#include <mkl_service.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace std;
namespace {
using Shell=shared_ptr<const bagel::Shell>;
struct TestBasis : bagel::gpu::GradientBasis {
  vector<Shell> source;
  vector<int> start, centers;
  void add(int l,int center) {
    const array<double,3> xyz={{0.31*center,0.24-0.09*center*center,-0.15*center}};
    auto s=make_shared<bagel::Shell>(true,xyz,l,vector<double>{0.8,1.7},
        vector<vector<double>>{{0.9,-0.12},{0.,0.8}},vector<pair<int,int>>{{0,2},{1,2}});
    source.push_back(s);
    start.push_back(n);
    centers.push_back(center);
    for (int i=0;i<s->num_contracted();++i) {
      const auto range=s->contraction_ranges()[i];
      shells.push_back({{xyz[0],xyz[1],xyz[2]},0.8,l,n,int(primitives.size()),range.second-range.first});
      atom.push_back(center);
      for (int j=range.first;j<range.second;++j)
        primitives.push_back({s->exponents()[j],s->contractions()[i][j]});
      n+=2*l+1;
    }
  }
};

vector<double> cpu(const TestBasis& ao,const TestBasis& aux,int natom,const vector<const double*>& density) {
  vector<double> ref(3*natom*density.size(),0.);
  auto stack=make_shared<bagel::StackMem>();
  Shell dummy=make_shared<bagel::Shell>(true);
  for (size_t i=0;i<ao.source.size();++i)
    for (size_t j=0;j<ao.source.size();++j)
      for (size_t c=0;c<aux.source.size();++c) {
        array<Shell,4> s={{dummy,aux.source[c],ao.source[i],ao.source[j]}};
        bagel::GradBatch g(s,0.,0.,true,stack);
        g.compute();
        int ids[]={-1,aux.centers[c],ao.centers[i],ao.centers[j]};
        if (g.swap0123()) { swap(ids[0],ids[2]); swap(ids[1],ids[3]); }
        if (g.swap01()) swap(ids[0],ids[1]);
        if (g.swap23()) swap(ids[2],ids[3]);
        for (int center=0;center<4;++center) {
          if (ids[center]<0) continue;
          for (int axis=0;axis<3;++axis) {
            const double* val=g.data(3*center+axis);
            for (int b=0;b<s[3]->nbasis();++b)
              for (int a=0;a<s[2]->nbasis();++a)
                for (int p=0;p<s[1]->nbasis();++p,++val) {
                  int x=aux.start[c]+p+aux.n*(ao.start[i]+a+ao.n*(ao.start[j]+b));
                  for (size_t t=0;t<density.size();++t)
                    ref[(t*natom+ids[center])*3+axis]+=*val*density[t][x];
                }
          }
        }
      }
  return ref;
}
} // namespace

void verify(int primary, int fitting, size_t small_budget) {
  const int natom=fitting+1;
  TestBasis ao,aux;
  for (int l=0;l<=primary;++l) { ao.add(l,l); ao.add(l,(l+1)%natom); }
  for (int l=fitting;l>=0;--l) aux.add(l,fitting-l);
  vector<double> a(ao.n*ao.n*aux.n),b(a.size()),out;
  mt19937 gen(431);
  uniform_real_distribution<double> uniform(-1.,1.);
  for (auto* q : {&a,&b}) for (double& v : *q) v=uniform(gen);
  vector<const double*> density={a.data(),b.data()};
  // Match GradEval_base's serial BLAS within each shell worker.
#ifdef HAVE_MKL_H
  mkl_set_num_threads_local(1);
#endif
  const auto ref=cpu(ao,aux,natom,density);
  for (int nt : {2,1}) {
    density.resize(nt);
    for (size_t budget : {small_budget,size_t(1)<<23}) {
      bagel::gpu::GradientStats stats;
      if (!bagel::gpu::df_gradient(ao,aux,natom,density,budget,2,out,stats) ||
          stats.peak>budget || out.size()!=size_t(nt*3*natom))
        throw runtime_error("unexpected DF derivative fallback or workspace");
      long double aa=0.,bb=0.,dd=0.;
      for (size_t i=0;i<out.size();++i) {
        const long double x=ref[i],y=out[i];
        aa+=x*x; bb+=y*y; dd+=(x-y)*(x-y);
      }
      const auto err=sqrt(dd/max({aa,bb,1.L}));
      cout<<"primary="<<primary<<" fitting="<<fitting<<" targets="<<nt
          <<" budget="<<budget<<" panels="<<stats.panels<<" error="<<err<<endl;
      if (!(err<=1.e-11) || !(aa>0.)) throw runtime_error("DF derivative mismatch");
    }
  }
  const auto expected=out;
  bagel::gpu::GradientStats stats;
  if (bagel::gpu::df_gradient(ao,aux,natom,density,1024,1,out,stats) || out!=expected)
    throw runtime_error("short budget changed output");
  // Keep even the unsupported triples within the allocated density.
  TestBasis small,bad_primary,bad_fitting;
  small.add(0,0);
  bad_primary.add(5,1);
  bad_fitting.add(7,1);
  if (bagel::gpu::df_gradient(small,bad_fitting,natom,density,1<<23,1,out,stats) || out!=expected)
    throw runtime_error("unsupported auxiliary shell changed output");
  if (bagel::gpu::df_gradient(bad_primary,small,natom,density,1<<23,1,out,stats) || out!=expected)
    throw runtime_error("unsupported shell changed output");
}

int main() try {
  verify(3,4,65536);
  verify(4,6,196608);
} catch (const exception& e) {
  cerr<<e.what()<<endl;
  return 1;
}
