// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/smith/caspt2/orthogonal_residual.h>
#include <src/smith/caspt2/cuda/residual.h>
#include <climits>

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
  bool pair_only_;

  static void require(bool ok) {
    if (!ok) throw std::runtime_error("resident_layout");
  }

  void check_sectors(const MultiTensor& mt, bool input) const {
    require(mpi__->size()==1 && (pair_only_ ? mt.nref()==DenominatorView::SEC_TOTAL :
            (mt.nref()==sectors || (mt.nref()==DenominatorView::SEC_TOTAL && !mt.at(sectors)))));
    for (size_t s=0; s<mt.nref(); ++s) {
      if (input && mt.fac(s)!=0.) throw std::runtime_error("reference_component");
      if (s==sectors && !pair_only_) continue;
      const auto& t = mt.at(s);
      require(t && t->allocated() && t->storage_window().initialized());
      if (!t->storage_window().is_local_storage()) throw std::runtime_error("nonlocal");
      if (pair_only_ && s!=arbs && s!=arst) {
        const auto& w=t->storage_window();
        require(!t->rank() && w.localsize()==1 && (!input || *w.local_data()==0.));
      }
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
  static gpu::a1::Dimensions dimensions(const Context& a) {
    auto dim=[](size_t n) {
      if (!n || n>INT_MAX) throw std::runtime_error("unsupported_dimensions");
      return int(n);
    };
    const auto& r=a.rdim_;
    if (!a.nc_) return {0,dim(a.na_),dim(a.nv_),0,0,dim(r[0]),0,0,dim(r[5]),0,
                        a.e0_,a.e0loc_,a.shift2_};
    return {dim(a.nc_),dim(a.na_),dim(a.nv_),dim(r[1]),dim(r[2]),dim(r[0]),dim(r[3]),
            dim(r[4]),dim(r[5]),dim(r[6]),a.e0_,a.e0loc_,a.shift2_};
  }

  static gpu::a1::Host factors(const Context& a) {
    const auto& p=a.phi_ret_;
    return {&a.eig_c_,&a.eig_v_,&a.F_cx_,&a.F_ca_,&a.F_xa_,
            &a.M_cx_arbi_,&a.M_xa_airj_,&a.v_airs_aibj_,
            &a.K_arbs_arbi_,&a.K_arbs_arbi_sw_,&a.K_risj_airj_,&a.K_risj_airj_sw_,
            &a.K_airs_arbi_,&a.K_airs_airj_,&a.Y_xx_,&a.Y_hh_,&a.Y_xh_,&a.Z_xxh_,&a.Z_xhh_,
            &a.W_tr_xxh_,&a.W_arbi_arst_,&a.W_tr_xhh_risj_,&a.W_airj_rist_,
            {&p[0],&p[1],&p[2],&p[3],&p[4],&p[5],&p[6]}};
  }

  static std::vector<gpu::a1::AibjTile> aibj_tiles(const Context& a,const Tensor& source) {
    const auto& w=source.storage_window();
    const auto& c=a.ax_c_;
    const auto& v=a.ax_v_;
    const auto& map=a.tmap_[DenominatorView::SEC_AIBJ];
    const size_t cv=c.total*v.total;
    if (!cv || cv>INT_MAX/cv || !w.is_local_storage() || w.localsize()!=cv*cv ||
        map.rank!=4 || map.nb[0]!=c.nblk || map.nb[1]!=v.nblk ||
        map.nb[2]!=c.nblk || map.nb[3]!=v.nblk) return {};
    std::vector<gpu::a1::AibjTile> tiles;
    const auto& ranges=source.indexrange();
    if (ranges.size()!=4) return {};
    size_t covered=0;
    for (size_t b=0;b<v.nblk;++b)
      for (size_t j=0;j<c.nblk;++j)
        for (size_t u=0;u<v.nblk;++u)
          for (size_t i=0;i<c.nblk;++i) {
            const size_t off=map.off4(i,u,j,b);
            const size_t pos=c.off[i]+c.total*(v.off[u]+v.total*(c.off[j]+c.total*v.off[b]));
            const size_t len=c.sz[i]*v.sz[u]*c.sz[j]*v.sz[b];
            const std::vector<size_t> keys={ranges[0].range().at(i).key(),ranges[1].range().at(u).key(),
                                            ranges[2].range().at(j).key(),ranges[3].range().at(b).key()};
            if (!len || off>cv*cv || len>cv*cv-off ||
                w.locate(generate_hash_key(keys))!=std::make_tuple(size_t(0),off,len)) return {};
            covered+=len;
            tiles.push_back({int(off),int(pos),int(c.sz[i]),int(v.sz[u]),int(c.sz[j]),int(v.sz[b])});
          }
    if (covered!=cv*cv) return {};
    return tiles;
  }

  // The redundant lambda source has seven sectors in one sparse RMA
  // window. Resolve their actual offsets independently of the orthogonal
  // windows, including split active indices and both halves of AIRS.
  // For MS-MR the raw slice has one reference's width. The output
  // instead has the full joint rank and a separate external tensor per
  // reference. Its tiles are resolved by the ordinary device_plan().
  static gpu::a1::SourcePlan lambda_plan(const Orthogonal_Basis& basis,int state,
                                        const IndexRange& active,const Tensor& src,
                                        const IndexRange& closed,const IndexRange& virt,
                                        bool redundant=false, int joint=-1, int ns=1) {
    using TileList=std::vector<gpu::a1::SourceTile>;
    const auto& dst=*basis.data(state);
    const auto& raw=src.storage_window();
    const size_t words=raw.localsize();
    require(ns>0 && dst.nref()==sectors+size_t(ns) &&
            ((ns==1 && joint==-1) || (ns>1 && joint>=0 && joint<ns)) &&
            raw.is_local_storage() && words && words<=INT_MAX &&
            active.size()>0 && closed.size()>0 && virt.size()>0);
    const size_t a=active.size(), c=closed.size(), v=virt.size();
    require(a*a<=words && a*a*a<=words);
    const size_t ranks[]={a*a,a,a,a*a,2*a*a,a*a*a,a*a*a};
    gpu::a1::SourcePlan plan;
    size_t offset=0;
    using Axes=std::vector<const IndexRange*>;
    auto append=[&](TileList& tiles,const RMAWindow<double>& w,size_t physical,
                    const Axes& axes,std::array<size_t,4> strides,size_t start) {
      gpu::a1::SourceTile t{0,0,{1,1,1,1},{}};
      std::vector<size_t> keys(axes.size());
      for (size_t d=0;d<axes.size();++d) {
        require(strides[d] && strides[d]<=words);
        t.stride[d]=int(strides[d]);
      }
      const auto visit=[&](const auto& self,size_t d,size_t base,size_t len) -> void {
        if (d==axes.size()) {
          size_t rank,off,n;
          std::tie(rank,off,n)=w.locate(generate_hash_key(keys));
          require(!rank && len==n && off<=w.localsize() && n<=w.localsize()-off && base<words);
          t.physical=int(physical+off);
          t.base=int(base);
          tiles.push_back(t);
          return;
        }
        size_t pos=0;
        for (const Index& i:*axes[d]) {
          require(i.size() && i.offset()==axes[d]->front().offset()+pos && len*i.size()<=words);
          t.n[d]=int(i.size());
          keys[d]=i.key();
          self(self,d+1,base+pos*strides[d],len*i.size());
          pos+=i.size();
        }
        require(pos==size_t(axes[d]->size()));
      };
      visit(visit,0,start,1);
    };
    const auto A=&active, C=&closed, V=&virt;
    const Axes external[]={{V,V},{V,C,V},{C,V,C},{C,C},{C,V},{V},{C}};
    for (size_t s=0;s<sectors;++s) {
      const size_t r=ranks[s];
      const auto shalf=basis.shalf(s,joint>=0 ? joint : state);
      require(shalf.contiguous() && size_t(shalf.ndim())==ns*r && size_t(shalf.mdim())==r &&
              dst.at(s) && dst.at(s)->allocated());
      const auto& w=dst.at(s)->storage_window();
      const auto& ranges=dst.at(s)->indexrange();
      require(w.is_local_storage() && ranges.size()==external[s].size()+1 &&
              size_t(ranges[0].size())==ns*r && ranges[0].front().offset()==0);
      Axes output{&ranges[0]};
      std::array<size_t,4> stride{1};
      size_t n=r;
      for (size_t d=1;d<ranges.size();++d) {
        require(ranges[d]==*external[s][d-1] && n*size_t(ranges[d].size())<=words-offset);
        output.push_back(&ranges[d]);
        stride[d]=n;
        n*=ranges[d].size();
      }
      require(w.localsize()==n*ns);
      plan.sectors[s]={int(r),int(n/r),ranges[1].size(),ranges.size()>2 ? ranges[2].size() : 1,shalf.data()};
      if (!redundant && joint<0) append(plan.output,w,offset,output,stride,offset);
      auto input=[&](Axes axes,std::array<size_t,4> step,size_t extra=0) {
        // The redundant solution stores the two pairs in the reverse
        // order from the source, except for the two like-pair sectors.
        if (redundant && s!=arbs && s!=risj) {
          std::rotate(axes.begin(),axes.begin()+2,axes.end());
          std::rotate(step.begin(),step.begin()+2,step.end());
        }
        append(plan.input,raw,0,axes,step,offset+extra);
      };
      // For each physical axis give its stride in the matrix consumed
      // by S^(-1/2). The first axis of the matrix is the active tuple.
      switch (s) {
        case arbs: input({A,V,A,V},{1,r,a,r*v}); break;
        case arbi: input({C,V,A,V},{r*v,r*v*c,1,r}); break;
        case airj: input({C,A,C,V},{r*c*v,1,r,r*c}); break;
        case risj: input({C,A,C,A},{r,1,r*c,a}); break;
        case airs: input({A,A,C,V},{1,a,r,r*c});
                   input({C,A,A,V},{r,a,1,r*c},a*a); break;
        case arst: input({A,A,A,V},{a,a*a,1,r}); break;
        case rist: input({C,A,A,A},{r,a*a,1,a}); break;
      }
      offset+=n;
    }
    if (redundant || joint>=0) {
      require(c*v<=words/(c*v));
      append(plan.input,raw,0,{C,V,C,V},{1,c,c*v,c*v*c},offset);
      offset+=c*v*c*v;
    }
    require(offset==words);
    return plan;
  }

  ResidentLayout(const Context& a, const DenominatorView& dv, const MultiTensor& rhs)
      : pair_only_(!a.nc_) {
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
      if (pair_only_ && s!=arbs && s!=arst) {
        require(desc.empty_dummy && !p.rank && p.size==1);
        continue;
      }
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

  // Use device reordering only if every physical sector fits in the
  // existing action workspace. Limit extra PCIe traffic from discarded
  // rows and metadata to 1/16 of the retained vector.
  bool device_plan(gpu::a1::Layout& layout) const {
    if (pair_only_ || rows_>INT_MAX) return false;
    size_t remaining=(rows_+rows_/16)*sizeof(double);
    for (size_t s=0;s<sectors;++s) {
      const Plan& p=plans_[s];
      auto& v=layout[s];
      if (!p.size || p.size>rows_ || p.size>remaining/sizeof(double)) return false;
      v.words=p.size;
      remaining-=p.size*sizeof(double);
      v.tiles.clear();
      for (const Tile& b : p.tiles) {
        for (const Run& r : p.runs[b.slice]) {
          if (remaining<sizeof(gpu::a1::LayoutTile)) return false;
          remaining-=sizeof(gpu::a1::LayoutTile);
          const int dst=r.retained==Context::kNullIdx ? -1 : int(b.compact+r.retained);
          v.tiles.push_back({int(b.physical+r.row),dst,int(b.n0),int(r.count),
                             int(b.n1),int(b.n2),int(b.n3)});
        }
      }
    }
    return true;
  }

  double start(gpu::a1::Residual& graph, const gpu::a1::Layout& layout,
               const MultiTensor& rhs, double min_norm) const {
    validate(rhs,true);
    std::array<const double*,sectors> inputs;
    for (size_t s=0;s<sectors;++s)
      inputs[s]=rhs.at(s)->storage_window().local_data();
    return graph.start_tiled(layout,inputs,min_norm);
  }

  void read(gpu::a1::Residual& graph, const gpu::a1::Layout& layout,
            MultiTensor& dst, bool sigma) const {
    validate(dst,false);
    for (size_t s=0;s<dst.nref();++s) dst.fac(s)=0.;
    for (size_t s=0;s<sectors;++s) {
      auto& w=dst.at(s)->storage_window();
      RMAWindow<double>::visit_local({&w},{&w},
          [&](size_t,const std::vector<const double*>&,const std::vector<double*>& out) {
        graph.read_tiled(s,layout[s],out[0],sigma);
      });
    }
  }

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
    if (pair_only_) {
      // The compact vector omits all six scalar placeholders.
      for (size_t s=0;s<dst.nref();++s)
        if (s!=arbs && s!=arst) dst.at(s)->zero();
    }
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
