// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/cuda/ozaki.h>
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

// Shared by molecule.gpu and casscf_opt.gpu.
struct CasGpuOptions {
  int device = 0;
  double fraction = 0.8;
  bool ozaki2 = false, csf = true, ci_spectrum = true;
  bool strict_fp64 = false;
  std::string precision = "fast";

  template<class Tree>
  static CasGpuOptions parse(const Tree& input) {
    CasGpuOptions opt;
    opt.device = cas_option(input, "device", opt.device);
    opt.fraction = cas_option(input, "memory_fraction", opt.fraction);
    if (opt.device < 0 || !(opt.fraction > 0. && opt.fraction <= 1.))
      throw std::invalid_argument("CUDA CASSCF requires device >= 0 and 0 < memory_fraction <= 1");
    ozaki::reject_overrides(input);
    opt.precision = cas_option(input, "precision", opt.precision);
    const ozaki::Policy policy(opt.precision);
    opt.strict_fp64 = policy.fp64;
    opt.ozaki2 = !policy.fp64;
    opt.csf = cas_option(input, "csf", opt.csf);
    opt.ci_spectrum = cas_option(input, "ci_spectrum", opt.ci_spectrum);
    return opt;
  }
};

} }  // namespace bagel::gpu
