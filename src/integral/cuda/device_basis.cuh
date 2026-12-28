// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/integral/cuda/basis.h>
#include <src/util/cuda/runtime.cuh>
#include <src/util/constants.h>
#include <map>
#include <tuple>

namespace bagel {
namespace gpu {
#include "integrals.cuh"

constexpr int primary_lmax = 4;
constexpr int auxiliary_lmax = 6;

struct DeviceBasis {
  Buffer<Shell> shells;
  Buffer<Primitive> prim;
  // Reuse measurements only within this basis, device and batch size class.
  mutable std::map<std::tuple<int, int, size_t, int>, bool> sliced;
  bool profile = false;
  void init(const Basis& b, bool log = false) {
    profile = log;
    sliced.clear();
    shells.upload(b.shells);
    prim.upload(b.primitives);
  }
};

void integrals(const Basis& ao, const Basis& aux, const DeviceBasis& dev, int begin, int end, int q0, int ld,
                      double* dst, bool metric = false, const int* keep = nullptr);
}  // namespace gpu
}  // namespace bagel
