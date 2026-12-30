// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/method.h>

namespace bagel { namespace posthf {
inline bool is_adc(const std::string& title) {
  return title=="adc(2)" || title=="adc2";
}

// Consumers of the canonical Fock matrix from the preceding DF-RHF block.
inline bool needs_rhf(const std::string& title) {
  return cc::is_method(title) || is_adc(title);
}
} }
