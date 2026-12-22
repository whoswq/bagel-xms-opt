// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stdexcept>
#include <string>

namespace bagel { namespace gpu {

// PTree::get(key, default) also returns the default for a malformed value.
// A failed conversion must not silently change a backend or precision.
template<class T, class Tree>
T cas_option(const Tree& options, const char* key, T fallback) {
  if (!options.get_child_optional(key)) return fallback;
  try {
    return options.template get<T>(key);
  } catch (const std::exception& e) {
    throw std::invalid_argument(std::string("Invalid GPU option ") + key + ": " + e.what());
  }
}

// Shared by molecule.gpu and casscf_opt.gpu. Resolve inheritance before
// the shape planner can disable DF trials independently of the CI solver.
struct CasGpuOptions {
  int device = 0;
  double fraction = 0.8;
  bool ozaki2 = false, csf = true, ci_spectrum = true, schur_block = true;
  bool adaptive = false, trial_fp32 = false, cumulative_recovery = false;
  bool adaptive_davidson = false, adaptive_schur = false;
  bool strict_fp64 = false;

  template<class Tree>
  static CasGpuOptions parse(const Tree& input) {
    CasGpuOptions opt;
    opt.device = cas_option(input, "device", opt.device);
    opt.fraction = cas_option(input, "memory_fraction", opt.fraction);
    if (opt.device < 0 || !(opt.fraction > 0. && opt.fraction <= 1.))
      throw std::invalid_argument("CUDA CASSCF requires device >= 0 and 0 < memory_fraction <= 1");
    opt.ozaki2 = cas_option(input, "ozaki2", opt.ozaki2);
    opt.csf = cas_option(input, "csf", opt.csf);
    opt.ci_spectrum = cas_option(input, "ci_spectrum", opt.ci_spectrum);
    opt.schur_block = cas_option(input, "schur_block", opt.schur_block);
    const bool inherited = cas_option(input, "adaptive_precision", false);
    opt.adaptive = cas_option(input, "adaptive_casscf", inherited);
    opt.adaptive_davidson = cas_option(input, "adaptive_davidson", opt.adaptive);
    opt.adaptive_schur = cas_option(input, "adaptive_schur", opt.adaptive);
    opt.trial_fp32 = cas_option(input, "trial_fp32", false) && !opt.adaptive;
    opt.cumulative_recovery = cas_option(input, "cumulative_recovery", false);
    const auto precision = cas_option(input, "precision", std::string("fast"));
    if (precision != "fast" && precision != "fp64")
      throw std::invalid_argument("CASSCF GPU precision must be fast or fp64");
    opt.strict_fp64 = precision == "fp64";
    if (opt.strict_fp64) {
      opt.ozaki2 = opt.adaptive = opt.trial_fp32 = false;
      opt.adaptive_davidson = opt.adaptive_schur = false;
    }
    return opt;
  }
};

} }  // namespace bagel::gpu
