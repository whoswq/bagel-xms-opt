// SPDX-License-Identifier: GPL-3.0-or-later
// Replay five already audited roots, comparing complete arrays with saved
// double precision density data for those same coefficient columns.
#include <climits>
#include <fstream>
#include "walk.cuh"

using namespace tiled;
int main(int argc,char** argv) try {
  if (argc!=4) return 2;
  std::ifstream ints(argv[1],std::ios::binary),roots(argv[2],std::ios::binary),ref(argv[3],std::ios::binary);
  const int n=16,p=n*(n+1)/2,k=n*n,tile=131072;
  vector<double> hv(p*(p+1));
  double core;
  if (!ints.read(reinterpret_cast<char*>(&core),8) ||
      !ints.read(reinterpret_cast<char*>(hv.data()+p*p),8*p) ||
      !ints.read(reinterpret_cast<char*>(hv.data()),8*p*p) || ints.peek()!=EOF)
    throw runtime_error("Invalid input");
  for (int i=p*p;i<p*(p+1);++i) hv[i]*=2.;
  size_t free,total;
  check(cudaMemGetInfo(&free,&total));
  if (cold::device_room(free,0)<6*cold::GiB || cold::host_room(cold::available())<4*cold::GiB)
    throw runtime_error("Insufficient memory for Gram check");
  Blas blas;
  check(cublasCreate(&blas.h));
  Paths paths(n,n);
  Operator op(n,tile,paths,hv);
  Buffer<> c(op.m),one(k),gram(k*k);
  op.enable_oz(blas.h,0);
  vector<double> x(op.m),output(k*k),truth(k*k);
  int checks=0;
  double worst=0.,seconds=0.;
  for (int root=0;root<5;++root) {
    if (!roots.read(reinterpret_cast<char*>(x.data()),op.m*8))
      throw runtime_error("Invalid roots");
    c.upload(x);
    check(cudaDeviceSynchronize());
    const auto start=Clock::now();
    op.densities(blas.h,c.p,one.p,gram.p,Gram::automatic);
    check(cudaDeviceSynchronize());
    const double t=std::chrono::duration<double>(Clock::now()-start).count();
    seconds+=t;
    for (auto* src : {&one,&gram}) {
      if (!ref.read(reinterpret_cast<char*>(truth.data()),src->count*8)) throw runtime_error("Invalid reference");
      src->download(output.data(),src->count);
      double a=0.,b=0.,d=0.;
      for (size_t i=0;i<src->count;++i) {
        const double diff=truth[i]-output[i];
        a+=truth[i]*truth[i]; b+=output[i]*output[i]; d+=diff*diff;
      }
      const double error=std::sqrt(d/std::max(a,b));
      if (!std::isfinite(a+b+error) || !(error<=1.e-12)) throw runtime_error("Density error");
      worst=std::max(worst,error);
      ++checks;
    }
    std::printf("root=%d gram_s=%.6f worst_relative=%.12g\n",root,t,worst);
  }
  if (ref.peek()!=EOF || roots.peek()!=EOF) throw runtime_error("Trailing data");
  std::printf("checks=%d failed=0 abs_fallback=0 worst_relative=%.12g density_s=%.6f\n",checks,worst,seconds);
} catch (const std::exception& e) {
  std::fprintf(stderr,"Gram check failed: %s\n",e.what());
  return 1;
}
