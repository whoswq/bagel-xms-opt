// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/ladder.h>
#include <src/util/cuda/ozaki.cuh>

namespace bagel { namespace cc { namespace z_detail {

// Group k into the free column index of Z. Both the input and the
// packed panel have contiguous a, even across a partial final group.
template<bool Packed> struct Columns {
  int v,columns;
  size_t stride;
  const double* src;
  double* out;
  __device__ void operator()(size_t index) const {
    const int dc=index/columns, ka=index%columns;
    if constexpr (Packed) {
      const int d=dc/v,c=dc%v,k=ka/v,a=ka%v;
      out[index]=src[(k*v+d)*stride+packed(c,a)];
    } else out[index]=src[(ka/v)*stride+dc*v+ka%v];
  }
};

struct Restore {
  int v,columns;
  size_t stride;
  const double* src;
  double* out;
  __device__ void operator()(size_t i) const {
    const int ka=i%columns;
    out[ka/v*stride+(i/columns)*v+ka%v]=src[i];
  }
};

// Borrow dead ladder storage. The CRT query and numerical/time checks
// still run on the grouped shape. No changes to the FP64 reference path.
template<bool Packed,class Engine>
bool contract(Engine& B,size_t o,size_t v,size_t words,size_t budget,
              const double* tau,const double* input,double* out,double* work) {
#ifdef BAGEL_GEMMUL8
  const size_t vv=v*v,oo=o*o;
  if (oo<128 || vv<512 || vv>65536 || oo>65535) return false;
  const size_t limit=std::min({o,65535/v,std::min(words,budget/32)/(v*(vv+oo))});
  if (limit<2) return false;
  // Balance the groups so that a long integral run has few tail shapes.
  const size_t chunks=(o+limit-1)/limit,g=(o+chunks-1)/chunks;
  if (g*v<128 || double(oo)*g*v*vv<gpu::ozaki::Route::default_min_work) return false;
  const size_t stride=Packed ? pairs(v) : vv*v;
  for (size_t k=0;k<o;k+=g) {
    const size_t cols=std::min(g,o-k)*v;
    double* tmp=work+vv*cols;
    B.map(vv*cols,Columns<Packed>{int(v),int(cols),stride,input+k*(Packed ? v : 1)*stride,work});
    B.gemm('N','N',oo,cols,vv,1.,tau,work,0.,tmp);
    B.map(oo*cols,Restore{int(v),int(cols),oo*v,tmp,out+k*oo*v});
  }
  return true;
#else
  return false;
#endif
}

} } }
