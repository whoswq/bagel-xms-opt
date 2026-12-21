// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <functional>
#include <memory>

namespace bagel { namespace gpu {
class CasDF;

// Owned by the caller until all virtual tiles have completed. The VI
// block is materialized on the host only if the CPU recovery path needs it.
struct Nevpt2Factors {
  std::shared_ptr<void> owner;
  const double *vi=nullptr,*ax=nullptr;
  std::function<void(double*)> download_vi;
  std::size_t bytes=0;
};
Nevpt2Factors finish_nevpt2_df(CasDF& df, int closed, int active, int virt,
                              const double* coeff, double* ax, double* x0, double* y0);
} }
