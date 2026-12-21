// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/smith/caspt2/orthogonal_residual.h>

namespace bagel { namespace SMITH { namespace CASPT2 {

// The resident Schur vector concatenates sectors 0..6. Within each sector
// the retained active index is contiguous, followed by global outer indices
// in DenominatorView order. The plan holds only block and active-row data.
class ResidentLayout {
  using Context = OrthogonalResidualContext;
  static constexpr size_t sectors = DenominatorView::SEC_AIBJ;
  struct Run {
    size_t row, retained, count;
  };
  struct Tile {
    size_t key, physical, compact, slice, n0, n1, n2, n3;
    size_t size() const { return n0*n1*n2*n3; }
  };
  struct Plan {
    size_t size, rank, stride2, stride3;
    std::vector<IndexRange> ranges;
    std::vector<std::vector<Run>> runs;
    std::vector<Tile> tiles;
  };
  std::array<Plan,sectors> plans_;
  size_t rows_ = 0;

  static void require(bool ok) {
    if (!ok) throw std::runtime_error("resident_layout");
  }

  static void check_sectors(const MultiTensor& mt, bool input) {
    require(mpi__->size()==1 && (mt.nref()==sectors ||
            (mt.nref()==DenominatorView::SEC_TOTAL && !mt.at(sectors))));
    for (size_t s=0; s<mt.nref(); ++s) {
      if (input && mt.fac(s)!=0.) throw std::runtime_error("reference_component");
      if (s==sectors) continue;
      const auto& t = mt.at(s);
      require(t && t->allocated() && t->storage_window().initialized());
      if (!t->storage_window().is_local_storage()) throw std::runtime_error("nonlocal");
    }
  }

  void validate(const MultiTensor& mt, bool input) const {
    check_sectors(mt,input);
    for (size_t s=0; s<sectors; ++s) {
      const auto& t = mt.at(s);
      const auto& w = t->storage_window();
      const Plan& p = plans_[s];
      require(w.localsize()==p.size && t->indexrange()==p.ranges);
      for (const Tile& b : p.tiles)
        require(w.locate(b.key)==std::make_tuple(size_t(0),b.physical,b.size()));
    }
  }

  // Runs never cross an intermediate block. A discarded run is skipped on
  // input and zeroed on output, even when a whole block is in the nullspace.
  template<bool Pack>
  static void copy(const Plan& p, const double* src, double* dst) {
    auto transfer = [&](size_t physical, size_t compact, size_t n) {
      if (Pack) std::copy_n(src+physical,n,dst+compact);
      else      std::copy_n(src+compact,n,dst+physical);
    };
#ifdef _OPENMP
    const int nth = ::bagel::thread_budget::worker_threads();
    #pragma omp parallel for schedule(static) num_threads(nth) if(nth>1 && p.size>=65536 && p.tiles.size()>1)
#endif
    for (size_t idx=0; idx<p.tiles.size(); ++idx) {
      const Tile& b = p.tiles[idx];
      const auto& runs = p.runs[b.slice];
      if (runs.size()==1 && runs.front().retained==Context::kNullIdx) {
        if (!Pack) std::fill_n(dst+b.physical,b.size(),0.);
        continue;
      }
      size_t pos = b.physical;
      for (size_t k=0; k<b.n3; ++k)
        for (size_t j=0; j<b.n2; ++j) {
          const size_t col = b.compact+j*p.stride2+k*p.stride3;
          if (runs.size()==1 && b.n0==p.rank) {
            transfer(pos,col,b.n0*b.n1);
          } else {
            for (size_t i=0; i<b.n1; ++i)
              for (const Run& r : runs) {
                const size_t off = pos+i*b.n0+r.row;
                if (r.retained!=Context::kNullIdx) transfer(off,col+i*p.rank+r.retained,r.count);
                else if (!Pack) std::fill_n(dst+off,r.count,0.);
              }
          }
          pos += b.n0*b.n1;
        }
    }
  }

 public:
  ResidentLayout(const Context& a, const DenominatorView& dv, const MultiTensor& rhs) {
    require(a.ready());
    check_sectors(rhs,true);
    const auto* c = &a.ax_c_;
    const auto* v = &a.ax_v_;
    const Context::SectorAxisInfo* axes[sectors][3] =
        {{v,v},{v,c,v},{c,v,c},{c,c},{c,v},{v},{c}};
    for (size_t s=0; s<sectors; ++s) {
      const auto& desc = dv.sector(a.istate_,s);
      const auto& meta = dv.retained_meta(a.istate_,s);
      const auto& map = a.tmap_[s];
      const auto& slices = a.interm_slices_[s];
      Plan& p = plans_[s];
      p.ranges = rhs.at(s)->indexrange();
      p.rank = a.rdim_[s];
      p.size = desc.total_size;
      require(!desc.empty_dummy && desc.rank==map.rank && desc.rank>=2 && desc.rank<=4 &&
              p.ranges.size()==size_t(desc.rank) && desc.blocks.size()==map.phys_off.size() &&
              slices.size()==map.nb[0] && meta.full_dim==a.fdim_[s] && p.rank==meta.retained_rank);
      size_t retained = 0, full = 0;
      p.runs.resize(slices.size());
      for (const auto& sl : slices) {
        require(sl.o0==full && sl.n0 && sl.local_to_ret.size()==sl.n0);
        auto& runs = p.runs[sl.b0];
        for (size_t j=0; j<sl.n0; ++j,++full) {
          const size_t rr = sl.local_to_ret[j];
          const bool keep = meta.is_retained(full);
          require(rr==(keep ? retained : Context::kNullIdx));
          if (runs.empty() || keep!=(runs.back().retained!=Context::kNullIdx))
            runs.push_back({j,rr,0});
          ++runs.back().count;
          if (keep) ++retained;
        }
      }
      require(retained==p.rank && full==meta.full_dim);

      // Resolve block origins once. The MO offsets in the denominator are
      // absolute, while the compact outer axes each start at zero.
      require(p.ranges[0].range().size()==map.nb[0] && size_t(p.ranges[0].size())==full);
      size_t extent[4] = {full,1,1,1};
      for (int d=1; d<4; ++d) {
        const auto* axis = axes[s][d-1];
        require((axis!=nullptr)==(d<desc.rank));
        if (!axis) continue;
        require(axis->nblk==map.nb[d] && p.ranges[d].range().size()==axis->nblk &&
                size_t(p.ranges[d].size())==axis->total);
        extent[d] = axis->total;
      }
      require(p.size==full*extent[1]*extent[2]*extent[3]);
      p.stride2 = p.rank*extent[1];
      p.stride3 = p.stride2*extent[2];
      p.tiles.reserve(desc.blocks.size());
      std::vector<size_t> keys(desc.rank);
      for (size_t b3=0; b3<map.nb[3]; ++b3)
        for (size_t b2=0; b2<map.nb[2]; ++b2)
          for (size_t b1=0; b1<map.nb[1]; ++b1)
            for (size_t b0=0; b0<map.nb[0]; ++b0) {
              const size_t off = map.off4(b0,b1,b2,b3);
              const auto it = std::lower_bound(desc.blocks.begin(),desc.blocks.end(),off,
                  [](const DenomBlockDesc& b, size_t v) { return b.phys_off<v; });
              require(it!=desc.blocks.end() && it->phys_off==off && !it->empty_dummy);
              const size_t block[] = {b0,b1,b2,b3};
              size_t compact = rows_, stride = p.rank;
              for (int d=0; d<desc.rank; ++d) {
                const auto& index = p.ranges[d].range()[block[d]];
                require(index.offset()==it->off[d] && index.size()==it->n[d]);
                keys[d] = index.key();
                if (d) {
                  const auto& axis = *axes[s][d-1];
                  require(axis.goff[block[d]]==it->off[d] && axis.sz[block[d]]==it->n[d]);
                  compact += stride*axis.off[block[d]];
                  stride *= extent[d];
                }
              }
              require(generate_hash_key(keys)==it->key && slices[b0].n0==it->n[0] && slices[b0].o0==it->off[0]);
              p.tiles.push_back({it->key,off,compact,b0,it->n[0],it->n[1],it->n[2],it->n[3]});
              require(p.tiles.back().size()==it->bsz && off<=p.size && it->bsz<=p.size-off);
            }
      rows_ += p.stride3*extent[3];
    }
    validate(rhs,true);
  }

  size_t rows() const { return rows_; }

  void pack(const MultiTensor& src, double* dst) const {
    require(dst!=nullptr);
    validate(src,true);
    for (size_t s=0; s<sectors; ++s)
      copy<true>(plans_[s],src.at(s)->storage_window().local_data(),dst);
  }

  void unpack(const double* src, MultiTensor& dst) const {
    require(src!=nullptr);
    validate(dst,false);
    for (size_t s=0; s<dst.nref(); ++s) dst.fac(s) = 0.;
    for (size_t s=0; s<sectors; ++s) {
      auto& w = dst.at(s)->storage_window();
      RMAWindow<double>::visit_local({&w},{&w},
          [&](size_t,const std::vector<const double*>&,const std::vector<double*>& out) {
        copy<false>(plans_[s],src,out[0]);
      });
    }
  }
};

} } }
