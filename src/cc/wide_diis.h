// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/wide.h>
#include <src/cc/solver.h>

namespace bagel { namespace cc { namespace wide {
namespace diis_detail {

// Group all j<=i by i. Each earlier i contributes one diagonal
// triangle and one v-by-v rectangle for each smaller j.
inline size_t offset(size_t o,size_t v,size_t i,size_t j) {
  return o*v+(pairs(i)-i+j)*v*v+i*pairs(v);
}

struct Columns {
  double *errors[16],*candidates[16];
  int tail=0;

  // At a precision restart there are no surviving columns, so restore
  // the initial slot order without copying or touching any mapped pages.
  void reset(int depth,size_t words,size_t hot,double* ram,double* disk) {
    auto ptr=[&](size_t col) {
      return col<hot ? ram+col*words : disk+(col-hot)*words;
    };
    for (int h=0;h<depth;++h) {
      errors[h]=ptr(2*h);
      candidates[h]=ptr(2*h+1);
    }
    tail=depth-1;
  }

  // Only for an all-RAM arena. The last two contiguous columns overlap
  // the residual workspace. Before overwriting them move their contents
  // to the slot being evicted, preserving the logical Gram matrix order.
  void recycle(int slot,size_t words) {
    if (slot==tail) return;
    const double* src=errors[tail];
    double* dst=errors[slot];
    constexpr size_t chunk=8192;
    #pragma omp parallel for schedule(static) if(words>=32768)
    for (size_t i=0;i<2*words;i+=chunk)
      std::copy_n(src+i,std::min(chunk,2*words-i),dst+i);
    std::swap(errors[slot],errors[tail]);
    std::swap(candidates[slot],candidates[tail]);
    tail=slot;
  }
};

} // namespace diis_detail
} } }
