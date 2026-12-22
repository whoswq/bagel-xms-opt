// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/multi/casscf/cuda/ci/plan.h>
#include <cstdint>

namespace bagel::gpu::choice {
enum class Route { decline, native, pair, split };
struct Decision {
  Route route=Route::decline;
  size_t reserve=0, budget=0;
};

// Exact sizes for the private 32-bit product codes, including the dictionary.
// Keep the production width, root-count and path-count constraints.
inline size_t packed_bytes(int m,int roots,size_t paths,size_t nnz,size_t width) {
  return plan::CiPlan::matrix_bytes(m,roots,paths,nnz)-6*paths+8*width*width;
}
inline bool fits(int m,int pairs,int roots,size_t paths,size_t nnz,size_t width,size_t budget) {
  return width && width<=1024 && pairs<=63 &&
         plan::CiPlan{}.fits(m,pairs,roots,paths,nnz,SIZE_MAX) &&
         packed_bytes(m,roots,paths,nnz,width)<=budget;
}

inline size_t available(size_t free,size_t cap,size_t live,const plan::CiPlan& cfg,size_t limit) {
  return std::min(limit,cfg.matrix_budget(std::min(free,live<cap ? cap-live : 0)));
}

// Called on validated input dimensions. Keep the original allowance for
// iterative workspaces and maps. Substitute the graph for the two link sets.
inline Decision choose(const plan::CiPlan& cfg,int n,int ne,int m,int roots,
                       size_t links,size_t ordered,size_t native,size_t room,size_t shared) {
  const Decision original=native<=room ? Decision{Route::native,native,room-native} : Decision{};
  if (n<2 || n>12 || ne<0 || ne>12 || ne>2*n || ne%2 || roots<1 || roots>8 ||
      m<roots || m>(1<<18) || !links || links!=ordered || links>(1u<<25)) return original;
  const size_t p=n*(n+1)/2, rp=p*m;
  if (rp>(1u<<25) || native<40*links) return original;
  const auto& hw=cfg.device;
  const bool calibrated=hw.sm>0 && plan::valid_rate(hw.bandwidth) && plan::valid_rate(hw.fp64);
  // Let the original solver keep its cached eigenspace and Schur reuse.
  if (native<=room && (!calibrated || m<4.*hw.sm ||
      (cfg.spectrum && 16*size_t(m)*m<=std::min(hw.l2,room-native)))) return original;
  const size_t graph=native-40*links+4*(rp+1+m+1)+9*links+8*8192;
  const size_t indexed=graph+4*rp+size_t(m)*(p-n+1)+8*roots*(p+p*p+(p-n)*(p-n));
  if (graph>room) return original;
  // sum_i d_i(d_i+1) >= links + links^2/m. No scan of the host CSR.
  // A surviving candidate must still pass the exact GPU path and nnz checks.
  const size_t lower=links+links*links/m;
  if (calibrated && m>=4.*hw.sm && 4*size_t(m)+256<=shared &&
      fits(m,p,roots,lower,0,1,room-graph))
    return {Route::pair,graph,room-graph};
  if (indexed<=room) return {Route::split,indexed,room-indexed};
  return original;
}
} // namespace bagel::gpu::choice
