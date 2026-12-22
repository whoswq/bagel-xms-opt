// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/pt2/nevpt2/cuda/external.h>
#include <src/util/cuda/ozaki.cuh>

namespace bagel { namespace gpu { namespace nevpt2_ozaki {

// Keep the optional NEVPT2 launch calibration local to its two callers.
#if defined(BAGEL_GEMMUL8) && defined(BAGEL_NEVPT2_GPU_LAUNCH_MACS) && defined(BAGEL_NEVPT2_GPU_L2) && defined(BAGEL_NEVPT2_GPU_SM) && defined(BAGEL_NEVPT2_GPU_MIB)
class Route : public ozaki::Route {
  static double minimum_work(int mode,size_t scratch_bytes) {
    if (mode && scratch_bytes) {
      int device;
      check(cudaGetDevice(&device));
      cudaDeviceProp d{};
      check(cudaGetDeviceProperties(&d,device));
      // A trial includes encoding, CRT, validation and the reference
      // multiply. Keep the portable prior when the target has changed.
      if (d.multiProcessorCount==BAGEL_NEVPT2_GPU_SM && d.l2CacheSize==BAGEL_NEVPT2_GPU_L2 &&
          d.totalGlobalMem/(1024*1024)==BAGEL_NEVPT2_GPU_MIB)
        return std::max(1.e6,64.*BAGEL_NEVPT2_GPU_LAUNCH_MACS);
    }
    return ozaki::Route::default_min_work;
  }
public:
  Route(int mode,size_t scratch_bytes,int moduli=18)
    : ozaki::Route(mode,scratch_bytes,moduli,minimum_work(mode,scratch_bytes)) {}
};
#else
using Route = ozaki::Route;
#endif

} } } // namespace bagel::gpu::nevpt2_ozaki
