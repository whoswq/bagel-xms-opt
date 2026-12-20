// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/df/df.h>
#include <src/df/cuda/cas_lease.h>

namespace bagel {
namespace gpu {
// Single rank, energy-only RHF -> CASSecond. There is intentionally no
// host AO block. Half transforms have an ordinary distribution and can
// use BAGEL's metric for the initial independent active-integral check.
class ResidentDF final : public DFDist {
  mutable CasDFLease lease_;
 public:
  ResidentDF(CasDFLease lease, std::shared_ptr<Matrix> metric)
      : DFDist(lease.n, lease.q, nullptr, nullptr, std::move(metric), true), lease_(std::move(lease)) {}
  CasDFLease take() const {
    if (!lease_.owner) throw std::logic_error("RHF DF buffers already consumed");
    return std::move(lease_);
  }
};
}  // namespace gpu
}  // namespace bagel
