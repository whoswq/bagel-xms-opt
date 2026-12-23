// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/ozaki.h>
#include <src/util/cuda/resources.h>
#include <src/util/cuda/device_rates.h>
#include <src/multi/casscf/cuda/casscf.h>
#include <src/pt2/nevpt2/cuda/factors.h>
#include <src/multi/casscf/cuda/plan.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#if defined(BAGEL_CUSOLVER) && __has_include(<cusolverDn.h>)
#include <cusolverDn.h>
#define BAGEL_CAS_SOLVER 1
#endif
#ifdef BAGEL_GEMMUL8
#include <gemmul8.hpp>
#include <src/gpu/packed_encode.cuh>
#include <src/multi/casscf/cuda/ozaki/source.cuh>
#include <src/multi/casscf/cuda/ozaki/epilogue.cuh>
#include <src/multi/casscf/cuda/ozaki/project.cuh>
#include <src/multi/casscf/cuda/ozaki/mma.cuh>
#include <src/multi/casscf/cuda/ozaki/orbital.cuh>
#include <src/multi/casscf/cuda/ozaki/reduce_fused.cuh>
#endif
namespace bagel {
namespace gpu {
// The CASSCF kernels use the common allocation and transfer counters.
static thread_local Traffic& traffic = device_traffic();
#include <src/integral/cuda/integrals.cuh>
#ifdef BAGEL_GEMMUL8
#include <src/gpu/ozaki2.cuh>
#endif
#include <src/multi/casscf/cuda/resident.cuh>
}  // namespace gpu
}  // namespace bagel
