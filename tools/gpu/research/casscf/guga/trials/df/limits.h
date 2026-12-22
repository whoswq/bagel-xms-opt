// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cstdlib>
#include <string>
#include <cstdint>
#include <stdexcept>

namespace bagel::gpu::df_trial {
inline size_t amount(const char* name) {
  const char* s=std::getenv(name);
  const std::string value=s ? s : "";
  if (value.empty() || value.find_first_not_of("0123456789")!=std::string::npos ||
      std::stoull(value)>(SIZE_MAX>>20)) throw std::invalid_argument(name);
  return std::stoull(value)<<20;
}
inline size_t cap(size_t limit) {
  return std::min(limit,amount("BAGEL_TRIAL_MIB"));
}
}
