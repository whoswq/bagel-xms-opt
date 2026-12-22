// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <stdexcept>
#include <string>

namespace bagel { namespace gpu { namespace ozaki {

// Public precision profiles. Device kernels still decide whether a given
// product can be accelerated within the available memory and error budget.
struct Policy {
  static constexpr int critical = 20;
  static constexpr int correction = 18;
  const bool fast, fp64;
  const int setup, iteration;
  explicit Policy(const std::string& mode)
      : fast(mode=="fast"), fp64(mode=="fp64"), setup(fp64 ? 0 : critical),
        iteration(fp64 ? 0 : fast ? 14 : correction) {
    if (!fast && !fp64 && mode!="accurate")
      throw std::invalid_argument("GPU precision must be fp64, fast or accurate");
  }
};

template<class Tree>
inline void reject_overrides(const Tree& tree) {
  for (const char* key : {"ozaki", "ozaki_moduli", "ozaki2", "ozaki2_fixed_moduli", "ozaki2_metric_moduli",
                          "ozaki2_exchange_moduli", "iteration_moduli", "response_moduli", "reference_metric",
                          "metric_inverse", "adaptive_precision", "adaptive_scf", "adaptive_casscf",
                          "adaptive_davidson", "adaptive_schur", "schur_block", "trial_fp32", "cumulative_recovery"})
    if (tree.get_child_optional(key))
      throw std::invalid_argument(std::string("Removed GPU option ") + key + ". Use precision=fp64, fast or accurate.");
}

struct Stats {
  // Counts of committed products exclude the trial products.
  std::size_t ozaki_calls = 0, fp64_calls = 0, ozaki_probes = 0, ozaki_rejected = 0;
  std::size_t ozaki_reuse = 0, ozaki_abs_fallback = 0;
  double ozaki_error = 0., ozaki_ratio = 0.; // worst normalized error, first native/INT8 timing
};

} } } // namespace bagel::gpu::ozaki
