// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../../../util/cuda/device_rates.h"
#include <algorithm>
#include <cmath>
#include <climits>

namespace bagel { namespace gpu { namespace deci {

// Shared by the V2 layout search and the late-bound GPU schedule. Time
// in microseconds, bandwidth in GB/s, rates in Gop/s, storage in bytes.
struct ContractCost {
  double native_us=0, best_us=0, pack_us=0;
  int width=0, encoded_width=0;
  size_t encoding_bytes=0;
};
inline bool calibrated(const DeviceRates& h) {
  return h.sm>0 && h.fp64_gflops>0 && h.gb_s>0 && h.launch_us>0 &&
         std::isfinite(h.gb_s+h.fp64_gflops+h.launch_us);
}
inline double move_us(const DeviceRates& h,double bytes) {
  return bytes>0 ? h.launch_us+bytes/(1.e3*h.gb_s) : 0.;
}
inline ContractCost plan_product(const DeviceRates& h,int m,int n,int k,int moduli,
                                 size_t spare,double pack_bytes=0,double unpack_bytes=0) {
  ContractCost c;
  const int legacy=m>1 && n>1 && k>=4096 ? 2048 : k;
  c.width=legacy;
  if (!calibrated(h) || m<1 || n<1 || k<1) return c;
  const double mn=double(m)*n, reads=(double(m)+n)*k, ops=2.*mn*k;
  c.pack_us=move_us(h,2*pack_bytes)+move_us(h,2*unpack_bytes);
  const double blocks=std::ceil(m/64.)*std::ceil(n/64.);
  // Compare the direct GEMM to split-K schedules. Each slice produces
  // another copy of C, consumed by a separate reduction. Charge a whole
  // wave for a partially populated output grid, then handle the K tail.
  auto native=[&](int width) {
    const int count=k/width, tail=k%width;
    const double waves=blocks*count/h.sm;
    const double fill=waves/std::ceil(waves);
    const double math=ops/(1.e3*h.fp64_gflops*fill);
    const double mem=8.*(reads+mn*count)/(1.e3*h.gb_s);
    return h.launch_us*(1+int(tail!=0))+std::max(math,mem)
         +(count>1 ? move_us(h,8.*mn*(count+1)) : 0.);
  };
  c.native_us=native(legacy);
  if (legacy!=k) {
    // Do not increase the original workspace even when predicted faster.
    for (int width : {4096,8192,16384,32768,k}) {
      if (width>k || (width<k && k/width<2)) continue;
      const double t=native(width);
      if (t<c.native_us) { c.width=width; c.native_us=t; }
    }
  }
  c.best_us=c.native_us;
  if ((moduli!=14 && moduli!=20) || !(h.int8_gops>0) || !std::isfinite(h.int8_gops) ||
      std::min(m,n)<128 || std::max(m,n)>65535 || k<4096) return c;
  // R independent INT8 products, input range scan, conversion, residue
  // writes/reads, and CRT. The actual library query and paired trial are
  // authoritative. Amortize one FP64 validation over full equal slabs.
  for (int w : {2048,4096,8192,16384,32768,65536}) {
    const int count=k/w;
    if (count<2 || mn*w<5.e8 || mn*count>INT_MAX) continue;
    const double in=(double(m)+n)*w;
    const double need=moduli*(in+4.*mn)+8.*mn+4096.;
    if (need>spare) continue;
    const double dot=2.*mn*w*moduli/(h.int8_gops*1.e3);
    const double scan_encode=move_us(h,(16.+moduli)*in);
    const double products=h.launch_us+std::max(dot,(in+4.*mn)*moduli/(h.gb_s*1.e3));
    const double crt=move_us(h,(4.*moduli+8.)*mn);
    const double t=count*(scan_encode+products+crt+3*h.launch_us)
                  +c.native_us*(w+k%w)/k+move_us(h,8.*mn*(count+1));
    if (t<c.best_us) {
      c.best_us=t;
      c.encoded_width=w;
      c.encoding_bytes=size_t(std::ceil(need));
    }
  }
  return c;
}
} } }
