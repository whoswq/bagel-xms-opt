// SPDX-License-Identifier: GPL-3.0-or-later
// Check the implicit CSF diagonal against the complete ordered CPU sum.
#include <src/multi/casscf/cuda/ci/plan.h>
#include <src/multi/casscf/cuda/ci/tuning.h>
#include <src/util/cuda/runtime.cuh>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

namespace bagel { namespace gpu {
#include <src/multi/casscf/cuda/ci/sigma.cuh>
} }

int main() {
  using namespace bagel::gpu;
  // A partial last block, empty rows, repeated self links and nonadjacent
  // repeated non-self links. Zero integrals in the first call must not hide
  // a structural collision that contributes to the second diagonal.
  constexpr int n=131, p=6;
  std::vector<uint32_t> off{0},col;
  std::vector<double> val;
  std::vector<unsigned char> expected(n);
  for (int i=0;i<n;++i) {
    if (i%4) {
      for (int a=0;a<p;++a) {
        const int shift=(a==1 || a==3) ? 0 : ((i%4==2 && a==5) ? 1 : a+1);
        col.push_back(a*n+(i+shift)%n);
        val.push_back((a+1)*((i%3)-1.25));
        // Force the bounded self-link cache to overflow on certified
        // rows. Preserve every cross term after the switch to full scans.
        if (i%4==1 && !shift) for (int t=0;t<9;++t) {
          col.push_back(a*n+i);
          val.push_back(std::sin(t+.1*i));
        }
      }
      expected[i]=i%4==2;
    }
    off.push_back(col.size());
  }
  Buffer<uint32_t> offsets,columns;
  Buffer<> values,h,v,out(n);
  Buffer<unsigned char> full(n);
  offsets.upload(off);
  columns.upload(col);
  values.upload(val);
  check(cudaMemset(full.p,1,n));
  std::vector<unsigned char> flags(n);
  std::vector<double> one(p),two(p*p),got(n);
  int fallback=0;
  for (int pass=0;pass<3;++pass) {
    for (int a=0;a<p;++a) {
      one[a]=std::sin(a+pass);
      for (int b=0;b<p;++b) two[a*p+b]=pass*std::cos(a+b+pass);
    }
    h.upload(one);
    v.upload(two);
    ci_sigma::Csr csr{offsets.p,columns.p,values.p};
    ci_sigma::diagonal<<<(n+127)/128,128>>>(n,p,csr,h.p,v.p,out.p,full.p);
    check(cudaGetLastError());
    out.download(got.data(),n);
    full.download(flags.data(),n);
    if (flags!=expected) throw runtime_error("incorrect CSF link classification");
    double err=0.,cpu=0.,gpu=0.;
    for (int i=0;i<n;++i) {
      double d=0.;
      for (unsigned k=off[i];k<off[i+1];++k) {
        const int a=col[k]/n, j=col[k]%n;
        if (j==i) d+=val[k]*one[a];
        for (unsigned l=off[i];l<off[i+1];++l)
          if (col[l]%n==unsigned(j)) d+=.5*val[k]*two[a*p+col[l]/n]*val[l];
      }
      err=std::hypot(err,got[i]-d);
      cpu=std::hypot(cpu,d);
      gpu=std::hypot(gpu,got[i]);
    }
    const double rel=1.e-12*std::max(cpu,gpu);
    if (!std::isfinite(err) || !std::isfinite(rel) || err>std::max(rel,1.e-12))
      throw runtime_error("incorrect CSF diagonal");
    fallback+=err>rel;
    std::cout<<"pass="<<pass<<" norm_error="<<err<<'\n';
  }
  std::cout<<"checked=3 failed=0 abs_fallback="<<fallback<<'\n';
}
