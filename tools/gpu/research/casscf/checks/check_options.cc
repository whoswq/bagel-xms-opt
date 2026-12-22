// SPDX-License-Identifier: GPL-3.0-or-later
// Compile twice to check that only the diagnostic driver accepts overrides.
#include <src/multi/casscf/cuda/options.h>
#include <src/multi/casscf/cuda/ci/tuning.h>
#ifdef BAGEL_CI_DIAGNOSTICS
#include "ci_diagnostics.h"
#endif
#include <boost/property_tree/ptree.hpp>
#include <cassert>
#include <string>

using namespace bagel::gpu;
using boost::property_tree::ptree;

void check_invalid(const char* key, const char* value) {
  ptree tree;
  tree.put(key, value);
  try {
    CasGpuOptions::parse(tree);
    assert(false && "invalid input accepted");
  } catch (const std::invalid_argument& error) {
    assert(std::string(error.what()).find(key) != std::string::npos);
  }
}

void check_profile(const CasGpuOptions& opt, const char* name, int setup, int iteration) {
  assert(opt.precision == name);
  const ozaki::Policy policy(opt.precision);
  assert(policy.setup == setup && policy.iteration == iteration && policy.correction == 18);
  assert(opt.ozaki2 == (setup != 0) && opt.strict_fp64 == (setup == 0));
}

int main() {
  ptree tree;
  auto opt = CasGpuOptions::parse(tree);
  assert(opt.device == 0 && opt.fraction == .8 && opt.csf && opt.ci_spectrum);
  check_profile(opt, "fast", 20, 14);
  tree.put("device", 2);
  tree.put("memory_fraction", 1.);
  check_invalid("schur_block", "false");
  tree.put("precision", "accurate");
  opt = CasGpuOptions::parse(tree);
  assert(opt.device == 2 && opt.fraction == 1.);
  check_profile(opt, "accurate", 20, 18);
  tree.put("precision", "fp64");
  check_profile(CasGpuOptions::parse(tree), "fp64", 0, 0);
  tree.put("precision", "fast");
  check_profile(CasGpuOptions::parse(tree), "fast", 20, 14);
  check_invalid("iteration_moduli", "14");
  check_invalid("ozaki2_fixed_moduli", "18");
  check_invalid("ozaki2", "false");
  check_invalid("precision", "fp32");
  check_invalid("memory_fraction", "0");
  check_invalid("memory_fraction", "1.1");
  check_invalid("memory_fraction", "NaN");
  check_invalid("device", "-1");
  check_invalid("device", "typo");
  check_invalid("adaptive_casscf", "typo");
  check_invalid("trial_fp32", "typo");
  check_invalid("adaptive_davidson", "typo");

  const auto tuning = ci_tuning();
#ifdef BAGEL_CI_DIAGNOSTICS
  assert(tuning.matrix == CiTuning::Matrix::implicit && tuning.tiled_gemm && tuning.legacy_csr);
  assert(tuning.gram == 0 && tuning.davidson == 0 && tuning.spmm == 2);
  assert(tuning.schur_rhs == 0 && tuning.schur_fast == 0);
#else
  assert(tuning.matrix == CiTuning::Matrix::automatic && !tuning.tiled_gemm && !tuning.legacy_csr);
  assert(tuning.gram == -1 && tuning.davidson == -1 && tuning.spmm == 4);
  assert(tuning.schur_rhs == -1 && tuning.schur_fast == 3);
#endif
}
