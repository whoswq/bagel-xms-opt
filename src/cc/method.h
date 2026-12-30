// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stdexcept>
#include <string>

namespace bagel { namespace cc {
struct EomError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline bool is_cc3(const std::string& title) {
  return title=="cc3" || title=="eom-cc3";
}

inline bool is_eom(const std::string& title) {
  return title=="eom-ccsd" || title=="eom-cc3";
}

inline bool is_method(const std::string& title) {
  return title=="ccsd" || title=="ccsd(t)" || is_cc3(title) || is_eom(title);
}
} }
