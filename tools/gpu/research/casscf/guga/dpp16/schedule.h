// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "budget.h"
#include <cmath>
#include <cstdint>

namespace cold {
inline size_t setting(const char* name,size_t fallback) {
  const char* raw=std::getenv(name);
  if (!raw) return fallback;
  const std::string value(raw);
  if (value.empty() || value.find_first_not_of("0123456789")!=std::string::npos)
    throw std::invalid_argument(std::string("Invalid ")+name);
  return std::stoull(value);
}

// Bound solver allocations independently of the free memory seen by CUDA.
// Also leave driver and library headroom, even on exclusive devices.
inline size_t device_room(size_t free,size_t live) {
  const auto cap=setting("GUGA_GPU_BYTES",SIZE_MAX);
  const auto reserve=std::max(2*GiB,setting("GUGA_GPU_RESERVE_BYTES",2*GiB));
  return remaining(std::min(free,remaining(cap,live)),reserve-2*GiB);
}
inline size_t host_room(size_t free) {
  const auto reserve=std::max(GiB,setting("GUGA_HOST_RESERVE_BYTES",GiB));
  return remaining(free,reserve-GiB);
}

struct Rates {
  double up,down,pin_up,pin_down,hc; // bytes/s and seconds per vector
  size_t pin_bytes;
};
struct Layout {
  int capacity, q, h;
  double seconds=0.;
  bool pin_q=false,pin_h=false;
};

// Model one expansion cycle. Q is read twice for orthogonalization, then
// for projection and rotation. HQ is only read at rotation. Two output
// arrays temporarily cache Q, and one more block can cross during Hc.
inline Layout schedule(int n,int roots,Plan ceiling,size_t gpu_free,size_t host_free,
                       Rates r,int batch,size_t percent) {
  if (batch<1 || batch>roots || percent>100 || n<=0 || roots<=0 ||
      ceiling.capacity<ceiling.resident || ceiling.resident<4*roots ||
      !(std::isfinite(r.up+r.down+r.pin_up+r.pin_down+r.hc) &&
        std::min({r.up,r.down,r.pin_up,r.pin_down,r.hc})>0.))
    throw std::invalid_argument("Invalid scheduler input");
  const size_t stride=size_t(n)*8;
  // Beyond two output blocks, reuse up to one extra block of slack.
  const int total=std::min<size_t>(remaining(gpu_free,2*GiB)/stride,2*ceiling.resident+3*roots);
  // Two output blocks, new Q/HQ and a single shared staging block.
  const int kept=total-5*roots;
  const int max_width=std::numeric_limits<int>::max()/n;
  if (kept<2*roots || host_free<GiB) throw std::runtime_error("No safe streamed layout");
  for (int cap=ceiling.capacity;cap>ceiling.resident;cap-=roots) {
    if (size_t(2*cap-kept)>(host_free-GiB)/stride) continue;
    Layout best{cap,0,0,std::numeric_limits<double>::infinity()};
    for (int q=std::max(roots,kept-max_width);q<=std::min({kept-roots,max_width,cap-roots});++q) {
      const int h=kept-q;
      if (h>cap-roots) continue;
      for (int mode=0;mode<4;++mode) {
        const bool pq=mode&1,ph=mode&2;
        if (stride*((pq ? cap-q : 0)+(ph ? cap-h : 0))>r.pin_bytes) continue;
        const double uq=stride/(pq ? r.pin_up : r.up),uh=stride/(ph ? r.pin_up : r.up);
        const double dq=stride/(pq ? r.pin_down : r.down),dh=stride/(ph ? r.pin_down : r.down);
        double time=0.;
        int steps=0;
        for (int m=roots;m+batch<=cap;m+=batch) {
          const int x=std::max(m-q,0),y=std::max(m-h,0),tail=std::max(x-2*roots,0);
          time+=uq*(x+3*tail)+uh*y;
          if (pq) time-=std::min(uq*std::min(tail,roots),batch*r.hc);
          time+=dq*(std::max(m+batch-q,0)-x)+dh*(std::max(m+batch-h,0)-y);
          ++steps;
        }
        time/=steps;
        if (time<best.seconds) best={cap,q,h,time,pq,ph};
      }
    }
    if (best.seconds<=r.hc*batch*percent/100.) return best;
  }
  return {ceiling.resident,0,0};
}
} // namespace cold
