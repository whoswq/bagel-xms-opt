// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/integral/cuda/basis.h>
#include <src/util/cuda/runtime.cuh>
#include <src/util/constants.h>

namespace bagel {
namespace gpu {
#include "integrals.cuh"

struct DeviceBasis {
  Buffer<Shell> shells;
  Buffer<Primitive> prim;
  void init(const Basis& b) {
    shells.upload(b.shells);
    prim.upload(b.primitives);
  }
};

void integrals(const Basis& ao, const Basis& aux, const DeviceBasis& dev, int begin, int end, int q0, int ld,
                      double* dst, bool metric = false, const int* keep = nullptr);
}  // namespace gpu
}  // namespace bagel
