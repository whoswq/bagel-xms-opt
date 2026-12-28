// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <memory>
#include <cstddef>

namespace bagel { namespace gpu {
class Caspt2Denom {
  struct Storage;
  std::unique_ptr<Storage> data_;
public:
  enum class Form { Reduced, Coupled };
  struct Info {
    int rank, negative;
    double smallest, largest;
  };
  // Last coupled rank decision. Negative counts mean unavailable.
  struct Boundary {
    int candidates=0, expected=0, below=-1, above=-1;
    double distance=0., residual=-1., radius=0.;
  };
  Caspt2Denom(int n, std::size_t limit, bool verify);
  ~Caspt2Denom();
  // Coupled returns all n eigenpairs. Its optional projected output is
  // shalf * overlap and is formed using the same ordering as shalf.
  Info solve(const double* overlap, const double* work, double threshold, double* eigen, double* shalf,
             Form form = Form::Reduced, double* projected = nullptr);
  std::size_t bytes() const;
  int checked() const;
  int boundary_checks() const;
  int boundary_accepted() const;
  Boundary boundary() const;
  int absolute() const;
  double error() const;
};
} }
