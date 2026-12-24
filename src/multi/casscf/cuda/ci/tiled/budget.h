// SPDX-License-Identifier: GPL-3.0-or-later
// Host spill is bounded by available memory and applicable cgroup limits.
#pragma once
#include "../../../../../util/cuda/resources.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace cold {
constexpr size_t GiB=size_t(1)<<30;
inline size_t field(const char* file,const char* key) {
  std::ifstream f(file);
  std::string line,name;
  size_t kb;
  while (std::getline(f,line)) {
    std::istringstream in(line);
    if (in>>name>>kb && name==key) return kb*1024;
  }
  throw std::runtime_error("Missing host memory counter");
}

inline size_t remaining(size_t limit,size_t used) { return limit>used ? limit-used : 0; }

inline size_t available(bool probe_limits=true) {
  const size_t free=field("/proc/meminfo","MemAvailable:");
  const auto safe=[](size_t bytes) { return bytes-bytes/5; };
  size_t headroom=safe(free);
  if (const auto* raw=probe_limits ? std::getenv("GUGA_HOST_BYTES") : nullptr) {
    const std::string value(raw);
    if (value.empty() || value.find_first_not_of("0123456789")!=std::string::npos)
      throw std::invalid_argument("Invalid GUGA_HOST_BYTES");
    headroom=std::min(headroom,remaining(std::stoull(value),field("/proc/self/status","VmRSS:")));
  }
  std::ifstream cgroup("/proc/self/cgroup");
  std::string line;
  while (std::getline(cgroup,line)) if (line.rfind("0::/",0)==0) {
    std::string sub=line.substr(3);
    for (;;) {
      const std::string dir="/sys/fs/cgroup"+sub;
      size_t cap,used;
      if (std::ifstream(dir+"/memory.max")>>cap && std::ifstream(dir+"/memory.current")>>used) {
        // The production job also needs allocator and library headroom
        // when its cgroup, rather than physical memory, is limiting.
        const size_t room=remaining(cap,used);
        headroom=std::min(headroom,probe_limits ? room : safe(room));
      }
      if (sub=="/") break;
      sub.resize(std::max<size_t>(1,sub.rfind('/')));
    }
  }
  return headroom;
}

struct Plan { int resident,capacity; };
inline Plan plan(int n,int roots,int requested,int max_resident,size_t gpu_free,size_t host_free) {
  if (n<=0 || roots<=0 || roots>16 || requested<3*roots || requested>4096 || max_resident<3*roots)
    throw std::invalid_argument("Invalid Davidson allocation request");
  // The diagonal, integral panel and optional CRT workspace are already
  // allocated. Leave room for the solution, corrections and library scratch.
  const size_t pair=2*size_t(n)*sizeof(double);
  const size_t slots=remaining(gpu_free,2*GiB+pair*roots)/pair;
  const int fit=std::min<int>({int(std::min<size_t>(slots,4096)),max_resident,requested,
                               std::numeric_limits<int>::max()/n});
  const int resident=fit/roots*roots;
  if (resident<3*roots) throw bagel::gpu::CapacityError("Insufficient GPU memory for three Davidson blocks");
  if (host_free<GiB) throw bagel::gpu::CapacityError("Insufficient host memory for the Davidson reserve");
  if (resident==requested || resident<4*roots) return {resident,resident};
  // Subtract two device blocks before counting new host capacity.
  const int hot=resident-2*roots;
  const int extra=std::min<size_t>(requested-hot,(host_free-GiB)/pair);
  return {resident,std::max(resident,(hot+extra)/roots*roots)};
}
} // namespace cold
