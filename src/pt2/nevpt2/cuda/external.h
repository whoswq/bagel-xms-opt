// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <array>
#include <cstddef>
#include <string>

namespace bagel { namespace gpu {

// Host pointers, column major. The same semicanonical orbitals and whitening
// as the CPU assembly are required. Orbitals already exclude frozen columns.
struct Nevpt2ExternalInput {
  int naux = 0, nclosed = 0, nact = 0, nvirt = 0;
  double norm_thresh = 1.e-13;
  const double *vi = nullptr, *va = nullptr, *ia = nullptr; // [Q,v,i], [Q,a,v], [Q,a,i]
  const double *oeig = nullptr, *veig = nullptr;
  const double *rdm1 = nullptr, *kmat = nullptr, *rdm2 = nullptr, *kmat2 = nullptr;
  const double *hrdm1 = nullptr, *kmatp = nullptr, *hrdm2 = nullptr, *kmatp2 = nullptr;
  std::size_t max_bytes = 0; // upper bound on explicit device buffers, zero for automatic
  int tile = 0;              // optional upper bound on the virtual tile width
  int ozaki = 0;             // 0 native, 1 timed selection, 2 prefer validated INT8
  int device = 0, ozaki_moduli = 18;
  // Optional borrowed device equivalents. The caller owns them through the
  // end of this call, with their storage excluded from max_bytes.
  const double *device_vi = nullptr, *device_va = nullptr, *device_ia = nullptr;
};

struct Nevpt2GemmStats {
  // Counts of committed products exclude the trial products.
  std::size_t ozaki_calls = 0, fp64_calls = 0, ozaki_probes = 0, ozaki_rejected = 0;
  std::size_t ozaki_reuse = 0, ozaki_abs_fallback = 0;
  double ozaki_error = 0., ozaki_ratio = 0.; // worst normalized error, first native/INT8 timing
};

struct Nevpt2ExternalResult : Nevpt2GemmStats {
  std::array<double,5> energy{}; // (+0), (+1), (-1), (+2), (-2)
  std::string reason;
  int tile = 0;
  std::size_t bytes = 0;
  double seconds = 0.;
  bool resident = false;
  std::size_t fused_pairs = 0;
};

// A false return leaves all five energies zero. Recompute the group on CPU.
bool nevpt2_external(const Nevpt2ExternalInput& in, Nevpt2ExternalResult& out);

} }
