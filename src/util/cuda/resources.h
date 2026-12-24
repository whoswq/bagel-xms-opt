// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace bagel { namespace gpu {

// A capacity rejection after exhausting the supported layouts must be
// visible to batch schedulers even when there is no benchmark wrapper.
struct CapacityError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Snapshot in bytes. Refresh after releasing a workspace or allocating a
// library handle. The driver has already excluded existing allocations.
struct MemoryBudget {
  std::size_t free, total;

  // cap is an optional limit on *new* allocations. reserve is future work.
  std::size_t available(double fraction, std::size_t cap = 0, std::size_t reserve = 0) const {
    if (!(fraction > 0 && fraction <= 1) || free > total)
      throw std::invalid_argument("invalid GPU memory budget");
    const auto scaled = fraction == 1 ? free : static_cast<std::size_t>(fraction * free);
    const auto limit = cap ? std::min(cap, scaled) : scaled;
    return limit > reserve ? limit - reserve : 0;
  }

  // Here the cap covers a whole stage, including 'live' bytes already held
  // by this job (e.g. an inherited DF buffer). Add back only our own bytes.
  std::size_t remaining(double fraction, std::size_t live, std::size_t cap = 0) const {
    const auto pool = free + std::min(live, total - std::min(free, total));
    return std::min(free, MemoryBudget{pool, total}.available(fraction, cap, live));
  }
};

} }
