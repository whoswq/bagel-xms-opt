// SPDX-License-Identifier: GPL-3.0-or-later
// FP64 fixed-input test of a fused Z action. Link cas_response.cu, CUDA and BLAS.
#include <src/util/math/cas_response.h>
#include <cuda_runtime.h>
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
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
