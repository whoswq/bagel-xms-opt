// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/pt2/cuda/csf.h>
#include <cuda_runtime.h>

namespace bagel { namespace gpu {

// CASPT2 band b has 32 rows of b+1 tiles. Only the last band may
// be incomplete. For p<=1600 the grid has at most 40800 y entries.
inline dim3 csf_prefix_grid(int rows,int p) {
  const int full=p/32;
  return dim3(1+(rows-1)/32,16*full*(full+1)+(p%32)*(full+1));
}

// CASPT2 groups columns by the higher index for prefix products.
// NEVPT2 groups by the lower index to match its host double slabs.
// Apply E_kl to D_ij = E_ij|psi>, then normal order in registers. Only
// ij<=kl is stored. One warp walks a single CSR row in its original order.
// A shared transpose coalesces both the gathers from D and stores to B.
template<bool HiOuter, bool LocalRows=false, class Csr=CiCsr>
__global__ void csf_pairs(int n, size_t rows, size_t offset, int k, Csr ops,
                          const double* singles_t, double* b) {
  const int p=n*n;
  int kl=blockIdx.y, first=blockIdx.z*32;
  if constexpr (HiOuter) {
    int tile=blockIdx.y, band=0;
    while (tile>=32*(band+1)) {
      tile-=32*(band+1);
      ++band;
    }
    kl=32*band+tile/(band+1);
    first=32*(tile%(band+1));
  } else if (first>kl) return;
  const int lane=threadIdx.x, ij=first+lane, base=blockIdx.x*32;
  __shared__ double block[32][33];
  for (int i=threadIdx.y;i<32;i+=blockDim.y) {
    double value=0.;
    if (base+i<k && ij<=kl) {
      // The optional sliced CSR renumbers its rows only. Its columns
      // and the normal-order correction still index the full bra.
      const size_t row=offset+base+i, pos=LocalRows ? size_t(kl)*k+base+i : kl*rows+row;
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
