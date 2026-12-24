// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <sys/resource.h>
#include <src/util/cuda/runtime.cuh>

namespace cold {
using namespace bagel::gpu;

struct Storage {
  double* ptr=nullptr;
  bool pinned=false;
  Storage(size_t count,bool try_pin) {
    if (!count) return;
    struct rlimit lim{};
    if (try_pin && getrlimit(RLIMIT_MEMLOCK,&lim)==0 && count*sizeof(double)<lim.rlim_cur) {
      const auto rc=cudaMallocHost(&ptr,count*sizeof(double));
      if (rc==cudaSuccess) pinned=true;
      else if (rc==cudaErrorMemoryAllocation) cudaGetLastError();
      else check(rc);
    }
    if (!pinned) ptr=new double[count];
  }
  Storage(const Storage&)=delete;
  ~Storage() { if (pinned) cudaFreeHost(ptr); else delete[] ptr; }
};
} // namespace cold
