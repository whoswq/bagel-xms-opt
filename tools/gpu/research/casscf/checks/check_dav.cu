// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/util/cuda/runtime.cuh>
#include <src/multi/casscf/cuda/ci/precondition.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <vector>
using bagel::gpu::ci_dav::corrected_step;
__global__ void calc(int n,const double* r,const double* d,double* y) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) y[i]=corrected_step(r[i],d[i]);
}
int main() {
  constexpr int n=1000003;
  std::mt19937_64 gen(9743);
  std::uniform_real_distribution<double> u(-1.,1.);
  std::vector<double> r(n),d(n),y(n);
  for(int i=0;i<n;++i) {
    d[i]=std::min(-.1,-std::ldexp(1.+std::abs(u(gen)),i%132-6));
    r[i]=u(gen);
  }
  d[0]=-1./FLT_MIN;
  d[1]=std::nextafter(d[0],-INFINITY);
  d[2]=-DBL_MAX;
  using namespace bagel::gpu;
  Buffer<> residual,diagonal,output(n);
  residual.upload(r);
  diagonal.upload(d);
  calc<<<(n+255)/256,256>>>(n,residual.p,diagonal.p,output.p);
  check(cudaGetLastError());
  output.download(y.data(),n);
  double cpu=0.,gpu=0.,err=0.,maxrel=0.;
  for(int i=0;i<n;++i) {
    const double x=r[i]/d[i];
    cpu=std::hypot(cpu,x);
    gpu=std::hypot(gpu,y[i]);
    err=std::hypot(err,y[i]-x);
    if(std::abs(x)>DBL_MIN) maxrel=std::max(maxrel,std::abs((y[i]-x)/x));
  }
  const double tol=1.e-12*std::max({1.,cpu,gpu});
  std::cout<<"n="<<n<<" norm_error="<<err<<" tol="<<tol<<" max_rel="<<maxrel<<"\n";
  if(!(err<=tol && std::isfinite(err) && std::isfinite(tol) && maxrel<=1.e-12)) return 1;
  r={DBL_MAX,-DBL_MAX,INFINITY,-INFINITY,NAN,1.,INFINITY};
  d={-.1,-2.,-.1,-.1,-.2,NAN,-INFINITY};
  residual.upload(r);
  diagonal.upload(d);
  calc<<<1,32>>>(int(r.size()),residual.p,diagonal.p,output.p);
  check(cudaGetLastError());
  output.download(y.data(),r.size());
  for(size_t i=0;i<r.size();++i) {
    const double x=r[i]/d[i];
    if(!(x==y[i] || (std::isnan(x) && std::isnan(y[i])))) return 1;
  }
  std::cout<<"checked=1 failed=0 abs_fallback=0 extremes="<<r.size()<<"\n";
}
