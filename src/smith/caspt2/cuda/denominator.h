// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <memory>
#include <cstddef>

namespace bagel { namespace gpu {
class Caspt2Denom {
  struct Storage;
  std::unique_ptr<Storage> data_;
public:
  struct Info {
    int rank, negative;
    double smallest, largest;
  };
  Caspt2Denom(int n, std::size_t limit, bool verify);
  ~Caspt2Denom();
  Info solve(const double* overlap, const double* work, double threshold, double* eigen, double* shalf);
  std::size_t bytes() const;
  int checked() const;
  int absolute() const;
  double error() const;
};
} }
