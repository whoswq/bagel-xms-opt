// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>

namespace bagel {
namespace gpu {

// A recycled Krylov basis is only valid for the CI roots of one macro step.
// The DF pair store lives on the GPU. With device_vectors, trial and out
// are device views into the trust-region Krylov basis.
class CasCISchur {
 public:
  virtual ~CasCISchur() = default;
  virtual bool begin(int ncsf, int roots, int active, int recycle,
                     const double* columns, const double* energies, const double* weights,
                     int maxiter, double rtol, double gap) = 0;
  virtual void factors(int q, int n, int closed, int virt, const double* resident,
                       const double* aa, const double* ca) = 0;
  virtual bool add(const double* trial, const double* coeff, const double* fock,
                   const double* rotation, double* out, std::size_t& iters,
                   std::size_t& sigmas, bool device_vectors) = 0;
};

}  // namespace gpu
}  // namespace bagel
