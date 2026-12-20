// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>

namespace bagel {
namespace gpu {
// The RHF driver transfers ownership of device memory without exposing
// CUDA types to host-only callers. raw[Q+q*pair] is the tensor before
// applying the supplied metric. Spectral leases use (W B, I). Optional
// packed[Q*stride+map[i*n+j]] contains all Q, including a zero sentinel
// for screened AO pairs. The inverse square root is column-major.
struct CasDFLease {
  std::shared_ptr<void> owner;
  const double *raw=nullptr, *metric=nullptr;
  int device=0, q=0, n=0;
  const double* packed=nullptr;
  const int* map=nullptr;
  int stride=0;
  // With a spectral projection raw is already W B. The identity is
  // implicit on device, explicit only for the host reference transform.
  bool whitened=false;
  // Keep transient packed planes separate so caches can reuse their space.
  std::shared_ptr<void> packed_owner;
};

// Additional bytes beyond a lease. Budget both complete response slabs
// before any scratch aliasing, a panel for active products, a second
// panel's worth of workspace for Ozaki, and the orbital Hessian buffers.
// Optional caches and wider tiles are sized against actual free memory.
inline size_t cas_df_min_bytes(int q,int n,int c,int a) {
  const size_t invalid=std::numeric_limits<size_t>::max();
  if (q<1 || n<1 || n>46340 || c<1 || a<1 || c>=n || a>=n-c) return invalid;
  const size_t o=c+a, qo=size_t(q)*o, nn=size_t(n)*n, aa=size_t(a)*a;
  if (qo>2147483647 || qo<size_t(n) || size_t(q)>size_t(n)*o) return invalid;
  const size_t pairs=size_t(n)*(n+1)/2, qa=size_t(q)*a;
  const size_t panel=std::max({nn,size_t(q)*n,qa*(n+a),size_t(q)*q*2});
  const size_t nr=size_t(c)*a+(n-o)*o;
  const size_t orbital=3*nn+2*nr+2*size_t(n)*a+aa;
  const size_t fixed=pairs*q+2*qo*n+3*qo*o+2*size_t(n)*o+aa;
  const size_t doubles=fixed+2*panel+orbital+aa*aa;
  return doubles>invalid/sizeof(double) ? invalid : doubles*sizeof(double);
}
}  // namespace gpu
}  // namespace bagel
