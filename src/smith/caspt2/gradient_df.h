// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <functional>
#include <memory>

namespace bagel {
class DFHalfDist;
class DFDist;
class Matrix;
class Reference;
namespace SMITH {

// The property solver is a short-lived copy. Borrow the gradient driver's
// occupied-orbital DF transform only after the large adjoint solve has ended.
class GradientDF {
  GradientDF* previous_;
  const Matrix* coeff_;
  const DFDist* df_;
  std::function<std::shared_ptr<const DFHalfDist>()> get_;
 public:
  GradientDF(const Matrix* coeff, const DFDist* df,
             std::function<std::shared_ptr<const DFHalfDist>()> get);
  ~GradientDF();
  GradientDF(const GradientDF&) = delete;
  GradientDF& operator=(const GradientDF&) = delete;
  static std::shared_ptr<const DFHalfDist> occupied(const Matrix* coeff, const DFDist* df);
  static std::shared_ptr<const Matrix> averaged_fock(const DFHalfDist* half,
      const std::shared_ptr<const Reference>& ref,
      const std::function<std::shared_ptr<const Matrix>()>& build, bool& hit);
};

} } // namespace bagel::SMITH
