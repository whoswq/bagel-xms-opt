// SPDX-License-Identifier: GPL-3.0-or-later
// Compare fused and precontracted Z actions against the original FP64 DF action.
#include <src/util/math/cas_response.h>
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
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
