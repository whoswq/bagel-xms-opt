// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/multi/casscf/cuda/ci/tuning.h>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace bagel { namespace gpu {

// Read the old kernel-comparison controls once, outside the timed Krylov
// loops. This header is only on the include path of a diagnostic build.
inline const CiTuning& ci_tuning() {
  static const CiTuning settings = [] {
    CiTuning t;
    auto integer = [](const char* key, int fallback) {
      const char* value = std::getenv(key);
      if (!value) return fallback;
      size_t end = 0;
      const int parsed = std::stoi(value, &end);
      if (value[end]) throw std::invalid_argument(std::string("Invalid diagnostic flag ") + key);
      return parsed;
    };
    if (const char* value = std::getenv("BAGEL_CAS_H")) {
      const std::string mode(value);
      if (mode == "csr") t.matrix = CiTuning::Matrix::csr;
      else if (mode == "implicit") t.matrix = CiTuning::Matrix::implicit;
      else if (mode != "auto") throw std::invalid_argument("Invalid BAGEL_CAS_H");
    }
    if (const char* value = std::getenv("BAGEL_CUDA_SIGMA_GEMM"))
      t.tiled_gemm = std::string(value) == "tiled";
    if (const char* value = std::getenv("BAGEL_CUDA_SIGMA_CSR"))
      t.legacy_csr = std::string(value) == "legacy";
    t.gram = integer("BAGEL_CAS_GRAM", t.gram);
    t.davidson = integer("BAGEL_CAS_DAVIDSON", t.davidson);
    if (t.davidson < -1 || t.davidson > 3)
      throw std::invalid_argument("Invalid BAGEL_CAS_DAVIDSON");
    t.schur_rhs = integer("BAGEL_CAS_SCHUR_RHS", t.schur_rhs);
    t.schur_fast = integer("BAGEL_CAS_SCHUR_FAST", t.schur_fast);
    t.spmm = integer("BAGEL_CAS_SPMM", t.spmm);
    return t;
  }();
  return settings;
}

} }  // namespace bagel::gpu
