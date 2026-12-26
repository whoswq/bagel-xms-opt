// SPDX-License-Identifier: GPL-3.0-or-later
// Independent FP64 checks for the same tiled GEMM engine and storage plan
// used in the large CCSD(T) driver. No amplitude iteration or total energy.
#include <src/cc/wide_plan.h>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <vector>

namespace {
using namespace std;
using namespace bagel::cc::wide;

double compare(const vector<double>& a,const vector<double>& b) {
  double error=0.,peak=0.;
  for (size_t i=0;i<a.size();++i) {
    if (!isfinite(a[i]) || !isfinite(b[i])) throw runtime_error("nonfinite GEMM");
    error=max(error,abs(a[i]-b[i]));
    peak=max(peak,abs(a[i]));
  }
  if (!(peak>0.) || error>1.e-12*max(1.,peak)) throw runtime_error("wrong tiled GEMM");
  return error;
}

void check_layouts(Engine& gpu) {
  Engine cpu;
  constexpr size_t m=139,n=405;
  double worst=0.;
  for (char ta : {'N','T'}) for (char tb : {'N','T'})
    for (size_t k : {83,275}) for (double beta : {0.,1.,-.25}) {
      const size_t lda=(ta=='N' ? k:m)+3, ldb=(tb=='N' ? n:k)+7, ldc=n+17;
      vector<double> a((ta=='N' ? m:k)*lda), b((tb=='N' ? k:n)*ldb);
      vector<double> c(m*ldc,1.25),d(c);
      for (size_t i=0;i<a.size();++i) a[i]=sin(.007*(i+1));
      for (size_t i=0;i<b.size();++i) b[i]=cos(.017*i);
      cpu.gemm(ta,tb,m,n,k,-.5,a.data(),b.data(),beta,c.data(),lda,ldb,ldc);
      gpu.gemm(ta,tb,m,n,k,-.5,a.data(),b.data(),beta,d.data(),lda,ldb,ldc);
      worst=max(worst,compare(c,d));
    }
  // With 128-wide lanes the last 11 rows can retain all 275 entries
  // along K, even though the full-height tile requires a K sweep.
  if (!gpu.stats.launches || gpu.stats.reuse<72) throw runtime_error("missing GPU tile coverage");
  cout<<"CC_WIDE_CHECK products=24 max_abs="<<worst<<" launches="<<gpu.stats.launches
      <<" reuse="<<gpu.stats.reuse<<endl;
}

} // namespace

int main() {
  try {
    cout<<setprecision(12);
    auto small=make_cuda(0,.9,1ul<<20,128);
    if (!small) throw runtime_error("no CUDA staging space");
    check_layouts(*small);
    return 0;
  } catch (const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
  }
}
