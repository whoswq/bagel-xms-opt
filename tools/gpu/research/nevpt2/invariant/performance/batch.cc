// SPDX-License-Identifier: GPL-3.0-or-later
// A fresh molecule, RHF and SA-CASSCF object on every call. Reuse only the
// runtime (MPI, CUDA context and libraries) for the steady-state samples.
#include <cuda_runtime_api.h>
#define DYALL_BATCH
#include "../xms/current/bridge.cc"

extern "C" int start_runtime() try {
  static_variables();
  return 0;
} catch (const std::exception& e) {
  std::cerr << "BRIDGE_ERROR " << e.what() << std::endl;
  return 1;
}

extern "C" int finish_cuda() {
  int n = 0;
  return cudaDeviceSynchronize() != cudaSuccess || cudaGetDeviceCount(&n) != cudaSuccess || n != 1;
}
