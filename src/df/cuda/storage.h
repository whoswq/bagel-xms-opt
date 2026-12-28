// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <src/integral/cuda/basis.h>

namespace bagel {
namespace gpu {

// The reference whitener is symmetric and already available on the host.
// ||M||_1 * eps estimates the amplification of a unit-scale rounding
// perturbation. This is a dispatch heuristic, not an energy error bound.
inline double whitening_roundoff(const double* inverse_half, size_t q) {
  double largest = 0.;
  for (size_t j = 0; j < q; ++j) {
    double sum = 0.;
    for (size_t i = 0; i < q; ++i) sum += std::abs(inverse_half[j*q+i]);
    if (!std::isfinite(sum)) throw std::runtime_error("Nonfinite DF whitener");
    largest = std::max(largest, sum);
  }
  return largest * std::numeric_limits<double>::epsilon();
}

inline bool sensitive_whitener(double roundoff) {
  return roundoff > 1.e-12;
}

// An integral panel cannot end inside a contracted shell. Count triangular
// AO pairs rather than assuming a maximum shell width for the given basis.
inline size_t largest_shell_row(const Basis& ao) {
  size_t largest = 0;
  for (const auto& shell : ao.shells) {
    const size_t width = 2 * shell.l + 1;
    largest = std::max(largest, width * shell.offset + width * (width + 1) / 2);
  }
  return largest;
}

inline size_t integral_panel(size_t pairs, size_t minimum, size_t target, size_t spare, size_t q) {
  if (!q || !minimum || minimum > pairs) throw std::runtime_error("Invalid integral panel dimensions");
  // The storage plan already reserved two panels of the minimum size.
  return std::min({pairs, std::max(minimum, target), minimum + spare / (2 * q * sizeof(double))});
}

enum class Storage { Auto, Dense, Packed, Stream, Direct };

inline const char* storage_name(Storage mode) {
  switch (mode) {
    case Storage::Auto: return "auto";
    case Storage::Dense: return "dense";
    case Storage::Packed: return "packed";
    case Storage::Stream: return "stream";
    case Storage::Direct: return "direct";
  }
  throw std::logic_error("Invalid CUDA DF storage mode");
}

inline Storage parse_storage(const std::string& name) {
  for (auto mode : {Storage::Auto, Storage::Dense, Storage::Packed, Storage::Stream, Storage::Direct})
    if (name == storage_name(mode)) return mode;
  throw std::runtime_error("Unknown gpu.df_storage: " + name);
}

// Capacity and array sizes are in doubles. The pipeline uses a separate
// plan because it can keep only part of a compressed tensor on the device.
struct StoragePlan {
  Storage mode;
  size_t device, host, panel, columns;
};

inline StoragePlan plan_storage(Storage mode, size_t n, size_t q, size_t budget, size_t host_bytes,
                                bool cpu_integrals, bool ozaki2, size_t ao_row = 0, size_t aux_shell = 0) {
  if (!n || !q || n > 46340 || q > 2147483647)
    throw std::runtime_error("Invalid CUDA DF dimensions");
  const size_t n2 = n * n, pairs = n * (n + 1) / 2;
  const size_t fixed = q * q + 5 * n2;
  if (fixed >= budget) throw std::runtime_error("Insufficient CUDA DF memory budget");
  const size_t space = budget - fixed;
  // Leave room for the half transform and a tile of complete AO shell rows.
  const size_t reserve = std::max(2 * n2 * std::min<size_t>(q, 64), 20 * n * q);
  const size_t host = host_bytes / sizeof(double);
  if (mode == Storage::Auto) {
    if (n2 * q + reserve <= space) mode = Storage::Dense;
    else if (pairs * q + reserve <= space) mode = Storage::Packed;
    else if (pairs * q <= host && reserve <= space) mode = Storage::Stream;
    else mode = Storage::Direct;
  }
  const bool direct = mode == Storage::Direct, dense = mode == Storage::Dense, stream = mode == Storage::Stream;
  if (ozaki2 && !dense) throw std::runtime_error("gpu.ozaki2 requires dense DF storage");
  if (direct && cpu_integrals) throw std::runtime_error("Direct DF needs GPU integrals");
  if (stream && pairs * q > host) throw std::runtime_error("Insufficient host memory for packed DF stream");
  const size_t device = dense ? n2 * q : mode == Storage::Packed ? pairs * q : 0;
  if (!direct && device + reserve > space) throw std::runtime_error("Requested CUDA DF storage exceeds budget");
  const size_t scratch = space - device;
  // A direct panel contains whole auxiliary shells. A packed generation
  // panel must contain at least the longest triangular primary shell row.
  const size_t panel = direct ? std::min<size_t>(64, std::max({size_t(9), aux_shell, scratch / (6 * (pairs + n2))}))
                              : std::min(q, scratch / (2 * n2 + (stream ? pairs : 0)));
  if (!panel || (direct && (panel < aux_shell || panel * (pairs + n2) + 2 * n * q > scratch)))
    throw std::runtime_error("Insufficient DF panel memory");
  const size_t columns = std::min({pairs, scratch / (2 * q), std::max({n * 8, size_t(32768), ao_row})});
  if (!direct && columns < ao_row) throw std::runtime_error("Insufficient memory for AO row");
  return {mode, device, stream ? pairs * q : 0, panel, columns};
}

}  // namespace gpu
}  // namespace bagel
