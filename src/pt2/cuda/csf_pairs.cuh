// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/pt2/cuda/csf.h>
#include <cuda_runtime.h>

namespace bagel { namespace gpu {

// CASPT2 groups columns by the higher index for prefix products.
// NEVPT2 groups by the lower index to match its host double slabs.
// Apply E_kl to D_ij = E_ij|psi>, then normal order in registers. Only
// ij<=kl is stored. One warp walks a single CSR row in its original order.
// A shared transpose coalesces both the gathers from D and stores to B.
template<bool HiOuter>
__global__ void csf_pairs(int n, size_t rows, size_t offset, int k, CiCsr ops,
                          const double* singles_t, double* b) {
  const int p=n*n, kl=blockIdx.y, first=blockIdx.z*32;
  if (first>kl) return;
  const int lane=threadIdx.x, ij=first+lane, base=blockIdx.x*32;
  __shared__ double block[32][33];
  for (int i=threadIdx.y;i<32;i+=blockDim.y) {
    double value=0.;
    if (base+i<k && ij<=kl) {
      const size_t row=offset+base+i, pos=kl*rows+row;
      const auto end=ops.offsets[pos+1];
      for (auto m=ops.offsets[pos];m<end;++m)
        value+=ops.values[m]*singles_t[size_t(ops.columns[m])*p+ij];
      if (ij%n==kl/n) value-=singles_t[row*p+kl%n+n*(ij/n)];
    }
    block[i][lane]=value;
  }
  __syncthreads();
  for (int i=threadIdx.y;i<32 && first+i<=kl;i+=blockDim.y) {
    const int lo=first+i, col=HiOuter ? kl*(kl+1)/2+lo : lo*(2*p-lo+1)/2+kl-lo;
    if (base+lane<k) b[size_t(k)*col+base+lane]=block[lane][i];
  }
}

} }
