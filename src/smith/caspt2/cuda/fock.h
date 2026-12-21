// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <memory>
#include <vector>

namespace bagel { namespace gpu {
class CasDF;

// Borrow the white AO triangle in (Q,pair) or transposed (pair,Q) order.
const double* caspt2_whitened(CasDF& df, bool& transposed);
// Verification and recovery. No additional device allocation, even for (pair,Q).
void caspt2_download_white(CasDF& df, int q, int n, double* dst);

class Caspt2Fock {
  struct Storage;
  std::unique_ptr<Storage> data_;
public:
  // closed includes frozen columns. Host B(Q,AO,AO) and M(Q,Q) may be
  // null when resident is supplied. Keep the inputs alive through build().
  Caspt2Fock(int q, int n, int closed, int active, const double* raw, const double* metric,
             CasDF* resident, std::size_t budget);
  ~Caspt2Fock();
  // Host AO results in order: H+2Jc-Kc, that matrix plus 2Jw-Kw, and
  // H+2Jc-Kc-Kactive/2. The weighted active coefficients are C_A sqrt(gamma/2).
  void build(const double* coeff, const double* weighted, const double* hcore,
             double* closed_fock, double* fock1, double* cfock, double* audit_white = nullptr);
  // Consumes the half transform once. rotated starts at MO zero. The
  // optional closed-by-closed rotation includes frozen columns, virt excludes
  // frozen virtuals. The returned device pointer belongs to this object.
  const double* factors(const double* rotated, int core, int virt, const std::vector<int>& occupied_tiles,
                        const double* closed_rotation = nullptr);
  void download(double* host) const;
  std::size_t bytes() const;
  std::size_t peak_bytes() const;
};

} }
