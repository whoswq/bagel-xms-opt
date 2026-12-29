// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/wide_residual.h>
#include <src/cc/wide_compact.h>
#include <src/cc/wide_triples.h>
#include <src/util/cuda/resources.h>
#include <iostream>

namespace bagel { namespace cc { namespace wide {

// Count the high-water mark by lifetime. Reserve virtual address space
// separately from heap/pinned memory and the local file system.
struct Plan {
  size_t o,v,q,nao,n,x,amps,scratch,factors,integrals,small,tile,side;
  size_t history_words=0, file_words=0, ram=0, extra=0,shared=0;
  bool compact;
  bool df_disk,eri_disk,t_disk,r_disk,work_disk;
  Plan(size_t occ,size_t vir,size_t aux,size_t ao,size_t bytes,int history,bool gpu_enabled,bool triples,
       size_t panel_budget=std::numeric_limits<size_t>::max(),bool ram_only=false)
      : o(occ),v(vir),q(aux),nao(ao),n(o+v),x(o*v),compact(ram_only && !triples) {
    // The dense limit applies only to the individual local BLAS calls.
    // Bound the products below before constructing any large buffer.
    const size_t lp=std::numeric_limits<int>::max();
    if (sizeof(size_t)<8 || !o || !v || !q || n>nao || o>1289 || v>46340 ||
        nao>lp/q || history<1 || history>16)
      throw std::length_error("Unsupported wide CCSD dimensions");
    amps=x+x*x;
    scratch=compact ? compact_size(o,v) : residual_size(o,v);
    factors=(o*o+x+v*v)*q;
    integrals=o*o*o*o+x*o*o+x*x+(compact ? pairs(o)*pairs(v) : x*x);
    small=n+x+o*o+v*v;
    const size_t capacity=bytes/sizeof(double);
    // Leave page cache room when scratch is mapped. Double buffered
    // staging is bounded both by available host RAM and device capacity.
    const size_t budget=capacity-capacity/8;
    side=gpu_enabled ? 2048 : 0;
    while (side && (staging(side)>budget/6 || side/2>=std::max({n*n,q,x}))) side/=2;
    if (side<64) side=0;
    Data d{};
    d.o=o; d.v=v; d.q=q;
    if (panel_budget!=std::numeric_limits<size_t>::max()) {
      // A larger staging lane must never evict the last Davidson column.
      d.tile=1;
      const size_t floor=small+std::max(nao*q+n*q+2*nao*nao,residual_extra(d));
      while (side>64 && floor+staging(side)>panel_budget) side/=2;
    }
    // The cubic triples workspace makes rounding a width of 2 down to
    // 1 particularly expensive. Evaluate all feasible small widths.
    for (tile=std::min<size_t>(32,v);tile;--tile) {
      d.tile=tile;
      const auto transform=nao*q*tile+n*q+2*nao*nao;
      extra=small+staging(side)+std::max({transform,residual_extra(d),triples ? triples_extra(d) : size_t(0)});
      if (extra<=budget && (tile==1 || (extra<=budget/3 && extra<=panel_budget))) break;
    }
    if (!tile) throw gpu::CapacityError("Insufficient host memory for a wide CCSD tile");
    size_t available=budget-extra;
    auto spill=[&](size_t words) {
      if (words>available) {
        file_words+=words;
        return true;
      }
      available-=words;
      return false;
    };
    df_disk=spill(factors);
    t_disk=spill(amps);
    eri_disk=spill(integrals);
    r_disk=spill(amps);
    if (compact) shared=history_overlap(o,v,scratch);
    work_disk=spill(scratch-shared);
    const size_t column=history_length(o,v);
    history_words=std::min(available/column,size_t(2*history))*column;
    file_words+=2*history*column-history_words;
    ram=budget-available+history_words;
  }

  void print() const {
    std::cout<<"CC_WIDE_PLAN o="<<o<<" v="<<v<<" q="<<q<<" tile="<<tile
             <<" amplitude_words="<<amps<<" mapped_bytes="<<8*file_words
             <<" ram_bytes="<<8*ram<<" history_ram_bytes="<<8*history_words
             <<" extra_bytes="<<8*extra<<" compact="<<compact<<" residual_bytes="<<8*scratch
             <<" diis_reused_bytes="<<8*shared<<" eri_bytes="<<8*integrals
             <<" t_disk="<<t_disk<<" df_disk="<<df_disk
             <<" eri_disk="<<eri_disk<<" scratch_disk="<<work_disk<<std::endl;
  }
};
} } }
