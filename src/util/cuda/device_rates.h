// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <mutex>

namespace bagel { namespace gpu {

// Reuse the resident reference's event measurements across state teams.
// No CUDA handles or storage survive the reference. A missing sample, or
// a reference on another device, selects the uncalibrated implementation.
struct DeviceRates {
  int sm=0;
  double gb_s=0, fp64_gflops=0, int8_gops=0, launch_us=0;
  std::size_t l2_bytes=0;
};

inline DeviceRates device_rates(int ordinal,const DeviceRates* update=nullptr) {
  static std::mutex lock;
  static int last=-1;
  static DeviceRates rates;
  std::lock_guard<std::mutex> guard(lock);
  if (update) { last=ordinal; rates=*update; }
  return ordinal==last ? rates : DeviceRates{};
}

} }
