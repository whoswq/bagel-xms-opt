// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <memory>

namespace bagel {
namespace gpu {

// After next(), apply the response from trial_device() into image_device()
// before residual(). Null host vectors select this device-only path.
struct CasCITrust {
  // Optional diagonalization of the small projected matrix. The large
  // Krylov basis and all response vectors stay on the selected device.
  static constexpr int small_order=64;
  using Diagonalize=bool (*)(int,double*,double*);
  int host_projections=0;
  bool fast_preconditioner=false;
  virtual ~CasCITrust() = default;
  virtual bool next(double shift,double scale,double* trial) = 0;
  virtual double residual(const double* image,double& lambda,double& epsilon,double& step) = 0;
  virtual double last_min_eig() const = 0;
  virtual double finish(double* step) = 0;
  virtual const double* trial_device() const = 0;
  virtual double* image_device() = 0;
};

std::unique_ptr<CasCITrust> make_ci_tr(int n,int capacity,double radius,
                                      const double* gradient,const double* denominator,
                                      CasCITrust::Diagonalize diagonalize=nullptr);
} // namespace gpu
} // namespace bagel
