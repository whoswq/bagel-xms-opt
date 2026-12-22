// SPDX-License-Identifier: GPL-3.0-or-later
// Host-only, streaming two orientations of the project generator's projection.
#include <src/multi/casscf/cuda/ci/ci.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace bagel::gpu {
#include "blocks.h"
}
using namespace bagel::gpu;

template<class T> void read(T* p,size_t n) {
  if (!std::cin.read(reinterpret_cast<char*>(p),n*sizeof(T))) throw std::runtime_error("Missing input");
}
struct Matrix {
  std::vector<uint64_t> off;
  std::vector<uint32_t> col;
  std::vector<double> val;
  Matrix(size_t m,size_t nz): off(m+1),col(nz),val(nz) {
    read(off.data(),off.size());
    read(col.data(),nz);
    read(val.data(),nz);
  }
  CiCsr view() const { return {off.data(),col.data(),val.data(),val.size()}; }
};

int main() {
  uint32_t dims[3];
  read(dims,3);
  const uint32_t m=dims[0],d=dims[1],nz=dims[2];
  Matrix u(m,nz),t(d,nz);
  csf_blocks::Host map;
  const auto before=std::chrono::steady_clock::now();
  if (!map.build(m,d,u.view(),t.view())) throw std::runtime_error("Unexpected fallback");
  const auto delta=std::chrono::steady_clock::now()-before;
  std::mt19937 gen(4711);
  std::uniform_real_distribution<double> real(-1.,1.);
  for (const bool compress: {false,true}) {
    const uint32_t n=compress ? m : d;
    const auto& a=compress ? u : t;
    std::vector<double> input(compress ? d : m);
    std::generate(input.begin(),input.end(),[&]() { return real(gen); });
    for (uint32_t i=0;i<n;++i) {
      const uint32_t dest=compress ? i : map.perm[i];
      const auto row=map.rows[(compress ? 0 : m)+i];
      const auto p=row.code & ~csf_blocks::sign;
      double x=0.,y=0.;
      for (auto k=a.off[dest];k<a.off[dest+1];++k) x+=a.val[k]*input[a.col[k]];
      for (auto k=map.off[p];k<map.off[p+1];++k) {
        const auto src=row.base+map.col[k];
        const auto coeff=(row.code&csf_blocks::sign) ? -map.val[k] : map.val[k];
        y+=coeff*input[compress ? map.perm[src] : src];
      }
      if (x!=y || !std::isfinite(y)) throw std::runtime_error("Changed dot product");
    }
  }
  // Perturb every row value in late occurrences by the same factor. A
  // template mismatch in either orientation must refuse compact storage.
  for (auto* a:{&t,&u}) {
    for (size_t k=a->val.size()/2;k<a->val.size();++k) a->val[k]*=2;
    if (csf_blocks::Host{}.build(m,d,u.view(),t.view())) throw std::runtime_error("Missed mismatch");
    for (size_t k=a->val.size()/2;k<a->val.size();++k) a->val[k]*=.5;
  }
  std::cout<<"m="<<m<<" d="<<d<<" nnz="<<nz<<" types="<<map.types.size()
           <<" source="<<24*size_t(nz)+8*(m+d+2)<<" bytes="<<map.bytes()
           <<" host_ms="<<std::chrono::duration<double,std::milli>(delta).count()<<'\n';
}
