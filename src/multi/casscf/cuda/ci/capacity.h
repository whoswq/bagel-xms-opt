// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "plan.h"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace bagel::gpu::plan {

// A compressed reference has no determinant vector. It can only be
// consumed by a compatible, adjacent in-process energy method.
enum class EnergyConsumer { other, final, xms };
struct EnergyRequest {
  EnergyConsumer consumer=EnergyConsumer::other;
  int frozen=0, frozen_virtual=0;
  bool ram=true;
  size_t device_limit=0;
};
class EnergyScope {
  inline static thread_local EnergyRequest active_;
  EnergyRequest saved_=active_;
public:
  explicit EnergyScope(EnergyRequest next) { active_=next; }
  explicit EnergyScope(EnergyConsumer next) : EnergyScope(EnergyRequest{next}) {}
  ~EnergyScope() { active_=saved_; }
  EnergyScope(const EnergyScope&)=delete;
  EnergyScope& operator=(const EnergyScope&)=delete;
  static EnergyConsumer current() { return active_.consumer; }
  static const EnergyRequest& request() { return active_; }
};

// Explicit research driver only. A CSF-only archive cannot be handed to
// the generic determinant adapter, even when that path would fit in RAM.
class DirectCsfScope {
  inline static thread_local bool active_=false;
  bool saved_=active_;
public:
  DirectCsfScope() { active_=true; }
  ~DirectCsfScope() { active_=saved_; }
  DirectCsfScope(const DirectCsfScope&)=delete;
  DirectCsfScope& operator=(const DirectCsfScope&)=delete;
  static bool active() { return active_; }
};

enum class CapacityRoute { standard, compressed, host, reject };
struct CiCapacity {
  size_t rows, host, device, compressed_host, compressed_device;
  bool ordinary_indices;
  size_t rdm_device=0, rdm_limit=0;
  // Do not exclude a smaller tiled graph before host and device
  // headroom are checked together after the DF setup.
  size_t device_reserve() const {
    if (!ordinary_indices) return compressed_device;
    return compressed_host ? std::min(device,compressed_device) : device;
  }
  CapacityRoute route(size_t ram,size_t vram) const {
    if (host<=ram && device<=vram)
      return ordinary_indices ? CapacityRoute::standard : CapacityRoute::reject;
    if (!compressed_host)
      return host<=ram && ordinary_indices ? CapacityRoute::host : CapacityRoute::reject;
    return direct_route(ram,vram);
  }
  CapacityRoute direct_route(size_t ram,size_t vram) const {
    if (!compressed_host || (rdm_limit && rdm_device>rdm_limit)) return CapacityRoute::reject;
    if (compressed_host<=ram && compressed_device<=vram) return CapacityRoute::compressed;
    return CapacityRoute::reject;
  }
  // The orbital step can grow its cache between successive CI solves.
  // For an unleased direct reference cap the whole DF stage, leaving the
  // graph and minimum Davidson subspace plus AH and library headroom.
  double direct_df_fraction(double fraction,size_t available) const {
    constexpr size_t margin=size_t(256)<<20;
    if (!compressed_device || available<=compressed_device || available-compressed_device<=margin)
      return 0.;
    return fraction*(double(available-compressed_device-margin)/double(available));
  }
};

// Only an explicit direct request can use a compressed singlet graph
// below four orbitals or off half filling.
inline CiCapacity ci_capacity(int n,int electrons,int states,const std::string& path,
                              size_t xms_bytes=0,size_t rdm_limit=0,bool file_scratch=false) {
  const bool doublet=electrons%2!=0;
  if (n<2 || n>16 || electrons<1 || electrons>2*n ||
      (!doublet && (!tiled_singlet(n,electrons) || ((n<4 || electrons!=n) && !DirectCsfScope::active()))) ||
      states<1 || states>16)
    throw std::invalid_argument("Invalid CI capacity dimensions");
  constexpr size_t GiB=size_t(1)<<30;
  const int na=(electrons+1)/2,nb=electrons/2;
  const auto dims=ci_dimensions(n,electrons);
  const size_t det=dims.ndet,rows=dims.rows,k=n*n,p=n*(n+1)/2;
  if (rows<size_t(states)) throw std::invalid_argument("More CI states than CSFs");
  // Without a file these are lower bounds. A missing table alone must
  // never select a different solver if the ordinary layout fits.
  size_t map=rows,links=rows*na;
  std::ifstream file(path,std::ios::binary|std::ios::ate);
  if (file) {
    const auto bytes=file.tellg();
    uint64_t header[6],last;
    char magic[8];
    file.seekg(0);
    if (!file.read(magic,8) || std::memcmp(magic,"BGCSF01\n",8) ||
        !file.read(reinterpret_cast<char*>(header),48) || header[0]!=size_t(n) ||
        header[1]!=size_t(na) || header[2]!=size_t(nb) || header[3]!=det || header[4]!=rows ||
        !file.seekg(56+8*rows) || !file.read(reinterpret_cast<char*>(&last),8) ||
        last<rows || header[5]<links || last>UINT_MAX || header[5]>uint64_t(UINT_MAX)*16 ||
        bytes!=std::streamoff(56+8*(rows*(k+1)+2)+12*(last+header[5])))
      throw std::runtime_error("Invalid CSF capacity header or file size");
    map=last;
    links=header[5];
  }
  // Table and transpose, peak of symmetric row assembly or CI roots.
  const size_t table=8*(rows*(k+1)+det+3)+12*(links+2*map);
  const size_t host=table+12*links+std::max(20*(p*rows+1),4*(p*rows+1)+16*states*(det+rows));
  const size_t batched=batched_bytes(n,rows,det,states,links,links,map,map);
  const size_t wide=electrons<=14 ? streamed_bytes(n,rows,det,states,links,map,map) : 0;
  const bool indexed=links<=UINT_MAX && rows*k*states<=INT_MAX && det*states<=INT_MAX;
  // Library reserve + path codes + minimum three Q/HQ blocks, Ritz pair
  // and diagonal. Exact spin template bytes and tiles are rechecked live.
  const size_t compact_host=doublet ? 0 : 2*GiB+rows*(24+16*states);
  const size_t compact_gpu=doublet ? 0 : 2*GiB+12*rows+8*rows*(8*states+1)+8*std::min<size_t>(128,rows)*(2*p+1);
  CiCapacity plan{rows,host,wide ? std::min(wide,batched) : batched,compact_host,compact_gpu,indexed};
  if (xms_bytes) {
    // Keep both reference bases, but never add a transient density window
    // to T storage. Both graph representations must fit the later stage.
    const auto add=[](size_t a,size_t b) { return a>SIZE_MAX-b ? SIZE_MAX : a+b; };
    if (file_scratch) xms_bytes=0;
    const size_t retained=table+12*links+4*(p*rows+1)+16*det*states+8*rows*states;
    const size_t window=8*rows*(std::min(states,2)*(1+k)+2*k);
    plan.host=std::max(host,add(retained,std::max(window,xms_bytes)));
    if (doublet) return plan;
    plan.compressed_host=std::max(compact_host,add(16*rows*states,xms_bytes));
    // Minimum high-order strip for one orbital and the largest bra group.
    // Exact graph storage is checked again when its templates exist.
    const size_t panels=2+states/2, tile=std::min<size_t>(rows,128);
    size_t gram=0;
    for (size_t j=n;j<=k;j+=n) gram+=n*panels*j*(j+1)/2;
    const size_t stripe=n*(2*k-n+1)/2;
    plan.rdm_device=12*rows+8*(rows*(states+1+n)+k+gram+tile*(stripe+2*k*panels));
    plan.rdm_limit=rdm_limit;
    plan.compressed_device=std::max(compact_gpu,plan.rdm_device);
  }
  return plan;
}

} // namespace bagel::gpu::plan
