// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/df/df.h>
#include <src/df/cuda/cas_lease.h>

namespace bagel {
namespace gpu {
// A single geometry owns both the single-use RHF lease and, if needed,
// the raw AO block for derivative and subsequent host consumers.
class ResidentDF final : public DFDist {
  mutable CasDFLease lease_;
 public:
  ResidentDF(CasDFLease lease, std::shared_ptr<Matrix> metric, std::shared_ptr<DFBlock> host = nullptr)
      : DFDist(lease.n, lease.q, host, nullptr, std::move(metric), true), lease_(std::move(lease)) {
    if (!data2_ || data2_->ndim()!=naux_ || data2_->mdim()!=naux_ ||
        (host && (lease_.whitened || host->asize()!=naux_ || host->b1size()!=nindex1_ ||
                  host->b2size()!=nindex2_ || host->astart() || host->b1start() || host->b2start())))
      throw std::logic_error("Incompatible RHF host and device DF representations");
  }
  bool available() const { return bool(lease_.owner); }
  CasDFLease take() const {
    if (!lease_.owner) throw std::logic_error("RHF DF buffers already consumed");
    return std::move(lease_);
  }
};
}  // namespace gpu
}  // namespace bagel
