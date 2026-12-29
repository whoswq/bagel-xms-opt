// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stdexcept>
#include <string>

namespace bagel { namespace cc {
struct EomError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline bool is_method(const std::string& title) {
  return title=="ccsd" || title=="ccsd(t)" || title=="eom-ccsd";
}
} }
