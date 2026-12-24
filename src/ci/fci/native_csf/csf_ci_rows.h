// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <climits>
#include <src/ci/fci/native_csf/csf_ci_kernel.h>

namespace csf_ci {

// Keep the ordinary canonical kernel when its complete CI panels fit.
// Otherwise separate the row ranges of the products (outer) and of the
// much wider double-excitation matrix (slab). The remaining space is a
// bounded cache of rows reached through off-diagonal CSR entries.
struct RowPlan {
  bool streamed = false;
  size_t slab = 0, outer = 0, cache = 0, words = 0;
};

inline RowPlan plan_rows(size_t rows, size_t p, size_t states, size_t max_slab, size_t words) {
  RowPlan plan;
  const size_t limit = std::numeric_limits<int>::max();
  if (!rows || rows > limit || !p || p > 65535 || !states || states > limit/(p+1) ||
      !max_slab || words > std::numeric_limits<size_t>::max()/sizeof(double)) return plan;
  const size_t pairs = p*(p+1)/2, rhs = states*(p+1);
  const size_t dense = rhs + 2*p + 2*states + 1;
  max_slab = std::min(rows,max_slab);
  if (rows <= words/dense && words-rows*dense >= pairs) {
    plan.slab = std::min(max_slab,(words-rows*dense)/pairs);
    plan.words = rows*dense + plan.slab*pairs;
    plan.outer = rows;
    return plan;
  }

  // Global columns: projected roots, sum, cached term, two temporary
  // columns, the Fock-weighted ket and one row-to-slot index. Also allow
  // for the direct4 dot matrix. Table, optional D/F and packed weights
  // belong to their callers and are never copied in full here.
  const size_t fixed = 3*states + 4, inner = pairs + 2*p;
  if (rows > words/fixed || p*p > words-rows*fixed) return plan;
  const size_t room = words-rows*fixed-p*p;
  if (room < inner+rhs+p+1) return plan;
  plan.streamed = true;
  plan.slab = std::min({max_slab,size_t(2048),std::max<size_t>(1,room/4/(inner+rhs))});
  const size_t left = room-plan.slab*inner;
  plan.outer = std::min(rows,std::max(plan.slab,left/2/rhs));
  plan.cache = std::min(rows,(left-plan.outer*rhs)/(p+1));
  plan.words = words-room + plan.slab*inner + plan.outer*rhs + plan.cache*(p+1);
  return plan;
}

// A source row of a double excitation can refer to *any* row of the
// singles. Cache the touched rows in orbital-contiguous order. If even
// one neighbourhood does not fit, evaluate the missing entries directly.
template<class Fock>
class SingleRows {
  const bagel::csf_rdm4::CSR& ops_;
  const Fock& fock_;
  const size_t rows_, n_, p_;
  const double *ket_, *first_, *second_;
  std::vector<size_t> slot_, key_;
  std::vector<double> data_, weighted_;
  size_t used_ = 0;
  bool second_pass_ = false;

  double first(size_t r, size_t ij) const {
    return first_ ? first_[r+rows_*ij] : ops_.dot(rows_*ij+r,ket_);
  }
  double evaluate(size_t r, size_t ij) const {
    if (!second_pass_) return first(r,ij);
    if (second_) return second_[r+rows_*ij];
    double out = ops_.dot(rows_*ij+r,weighted_.data());
    for (size_t j=0; j<n_; ++j)
      out -= fock_.element(ij/n_,j)*first(r,ij%n_+n_*j);
    return out;
  }
  void clear() {
    for (size_t i=0; i<used_; ++i) slot_[key_[i]]=rows_;
    used_=0;
  }
  void mark(size_t r) {
    if (slot_[r]==rows_ && used_<key_.size()) {
      slot_[r]=used_;
      key_[used_++]=r;
    }
  }
 public:
  SingleRows(const bagel::csf_rdm4::CSR& ops, const Fock& fock, size_t rows, size_t cache,
             const double* ket, const double* d, const double* f, bool need_f)
      : ops_(ops), fock_(fock), rows_(rows), n_(fock.ndim()), p_(n_*n_),
        ket_(ket), first_(d), second_(f), slot_(rows,rows), key_(cache), data_(cache*p_) {
    if (need_f && !second_) {
      weighted_.resize(rows);
      const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nth) if(nth>1 && rows*p_>=16384)
#endif
      for (size_t r=0; r<rows; ++r) {
        double sum=0.;
        for (size_t ij=0; ij<p_; ++ij) sum+=first(r,ij)*fock_.data()[ij];
        weighted_[r]=sum;
      }
    }
  }

  double value(size_t r, size_t ij) const {
    const size_t id=slot_[r];
    return id==rows_ ? evaluate(r,ij) : data_[id*p_+ij];
  }

  void prepare(size_t begin, size_t count, bool second) {
    if (second!=second_pass_) clear();
    second_pass_=second;
    const auto mark_rows = [&]() {
      for (size_t i=0; i<count; ++i) mark(begin+i);
      for (size_t ij=0; ij<p_ && used_<key_.size(); ++ij) {
        const size_t off=ij*rows_+begin;
        for (auto k=ops_.offsets[off]; k<ops_.offsets[off+count]; ++k) mark(ops_.columns[k]);
      }
    };
    size_t prev=used_;
    mark_rows();
    if (prev && used_==key_.size() && used_<rows_) {
      clear();
      prev=0;
      mark_rows();
    }
    // Sorted misses keep each input CSR column close to sequential.
    std::sort(key_.begin()+prev,key_.begin()+used_);
    const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nth) if(nth>1 && (used_-prev)*p_>=16384)
#endif
    for (size_t lo=prev; lo<used_; lo+=32) {
      const size_t hi=std::min(lo+32,used_);
      for (size_t id=lo; id<hi; ++id) slot_[key_[id]]=id;
      for (size_t ij=0; ij<p_; ++ij)
        for (size_t id=lo; id<hi; ++id)
          data_[id*p_+ij]=(second && second_) ? second_[key_[id]+ij*rows_] : first(key_[id],ij);
      if (!second || second_) continue;
      // Only n values of D are needed at once. The LP64 pair count
      // implies n <= 255. Reuse the rest of each row for F.
      for (size_t id=lo; id<hi; ++id) {
        const size_t r=key_[id];
        double* dst=data_.data()+id*p_;
        for (size_t k=0; k<n_; ++k) {
          double line[256];
          for (size_t j=0; j<n_; ++j) line[j]=dst[k+n_*j];
          for (size_t l=0; l<n_; ++l) {
            double x=ops_.dot((k+n_*l)*rows_+r,weighted_.data());
            for (size_t j=0; j<n_; ++j) x-=fock_.element(l,j)*line[j];
            dst[k+n_*l]=x;
          }
        }
      }
    }
  }

  void doubles(size_t begin, size_t count, double* panel) const {
    const int nth=::bagel::thread_budget::worker_threads();
    const size_t blocks=(count+127)/128;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic,1) num_threads(nth) if(nth>1 && count*p_>=4096)
#endif
    for (size_t task=0; task<p_*blocks; ++task) {
      const size_t kl=p_-1-task/blocks, start=(task%blocks)*128;
      const size_t k=kl%n_, l=kl/n_, base=kl*(kl+1)/2;
      // Accumulate short row-major tiles in cache. Write back contiguous
      // groups of CSF rows for the column-major GEMM operand.
      for (size_t i=start; i<std::min(count,start+128); i+=8) {
        const size_t len=std::min<size_t>(8,count-i);
        for (size_t j0=0; j0<=kl; j0+=128) {
          const size_t width=std::min<size_t>(128,kl+1-j0);
          double tile[8][128];
          for (size_t d=0; d<len; ++d) {
            double* dst=tile[d];
            std::fill_n(dst,width,0.);
            const size_t r=begin+i+d, row=kl*rows_+r;
            for (auto e=ops_.offsets[row]; e<ops_.offsets[row+1]; ++e) {
              const size_t col=ops_.columns[e], id=slot_[col];
              const double v=ops_.values[e];
              if (id==rows_) {
                for (size_t j=0; j<width; ++j) dst[j]+=v*evaluate(col,j0+j);
              } else {
                const double* src=data_.data()+id*p_+j0;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j=0; j<width; ++j) dst[j]+=v*src[j];
              }
            }
            for (size_t j=0; j<n_ && l+n_*j<j0+width; ++j)
              if (l+n_*j>=j0) dst[l+n_*j-j0]-=value(r,k+n_*j);
          }
          for (size_t j=0; j<width; ++j)
            for (size_t d=0; d<len; ++d) panel[(base+j0+j)*count+i+d]=tile[d][j];
        }
      }
    }
  }
};

// Gather every destination, including those outside the current source
// block. Each CSR entry contributes exactly once, without transpose
// assumptions about the generators or concurrent writes to a CI row.
inline void gather_rows(const bagel::csf_rdm4::CSR& ops, size_t rows, size_t p, size_t states,
                        size_t begin, size_t count, const double* prod, double factor, double* out) {
  constexpr size_t chunk=64, width=8;
  const size_t blocks=(rows+chunk-1)/chunk;
  const int nth=::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) if(nth>1 && rows*p>=16384)
#endif
  for (size_t task=0; task<blocks*((states+width-1)/width); ++task) {
    const size_t r0=chunk*(task%blocks), s0=width*(task/blocks);
    const size_t len=std::min(chunk,rows-r0), ns=std::min(width,states-s0);
    double acc[width][chunk]{};
    for (size_t ij=0; ij<p; ++ij) {
      const size_t lo=ij*rows+r0;
      const double* src=prod+(ij*states+s0)*count;
      for (size_t i=0; i<len; ++i) {
        for (auto e=ops.offsets[lo+i]; e<ops.offsets[lo+i+1]; ++e) {
          const size_t j=size_t(ops.columns[e])-begin;
          if (j>=count) continue;
          for (size_t s=0; s<ns; ++s) acc[s][i]+=ops.values[e]*src[s*count+j];
        }
      }
    }
    for (size_t s=0; s<ns; ++s)
      for (size_t i=0; i<len; ++i) out[(s+s0)*rows+r0+i]+=factor*acc[s][i];
  }
}

template<class SlabScope = HostSlab, class Table, class Fock, class Gemm>
void contract_rows(const Table& table, const double* ket, const Fock& fock, const CanonicalWeights& w,
                   const RowPlan& plan, double factor, double* result, Gemm gemm,
                   const double* first=nullptr, const double* second=nullptr,
                   const FusedDirect4State* direct=nullptr) {
  const size_t rows=table.ncsf(), p=w.p, states=w.states;
  if (!plan.streamed || !plan.slab || !plan.cache || plan.slab>plan.outer || plan.outer>rows ||
      !ket || !result || !states || w.n!=table.norb() || w.n!=fock.ndim() ||
      rows>size_t(INT_MAX) || w.pairs>size_t(INT_MAX) || states>size_t(INT_MAX)/(p+1))
    throw std::invalid_argument("invalid CSF CI row plan");
  if (direct && (!direct->plan || !direct->out_p || direct->plan->bw!=w.bw || direct->plan->p!=p ||
                 direct->plan->blocks.size()!=w.nblocks))
    throw std::invalid_argument("incompatible CSF CI direct4 row plan");
  const auto& ops=table.excitations();
  SingleRows<Fock> singles(ops,fock,rows,plan.cache,ket,first,second,w.has_three);
  std::vector<double> panel(plan.slab*w.pairs), work(plan.slab*p), tmp(plan.slab*p);
  std::vector<double> dots(direct ? p*p : 0);
  std::vector<double> scalar(plan.outer*states), product(plan.outer*states*p);
  for (size_t start=0; start<rows; start+=plan.outer) {
    const size_t outer=std::min(rows-start,plan.outer);
    for (int pass=0; pass<=(w.has_three ? 1 : 0); ++pass) {
      const size_t ns=pass ? w.three_states : states;
      const size_t s0=pass && w.diag_state>=0 ? size_t(w.diag_state) : 0;
      const auto& blocks=pass ? w.three_blocks : w.two_blocks;
      for (size_t i=0; i<outer; i+=plan.slab) {
        const size_t count=std::min(outer-i,plan.slab), begin=start+i;
        singles.prepare(begin,count,pass);
        singles.doubles(begin,count,panel.data());
        SlabScope scope(panel.data(),int(count),w,ns,direct && !pass);
        const auto& col0=pass ? w.three_col0 : w.two_col0;
        gemm(count,ns,w.pairs,panel.data(),col0.data(),double(pass),scalar.data()+s0*outer+i,outer);
        if (!pass) {
          for (size_t ij=0; ij<p; ++ij)
            for (size_t r=0; r<count; ++r) work[ij*count+r]=singles.value(begin+r,ij);
          gemm(count,states,p,work.data(),w.one.data(),1.,scalar.data()+i,outer);
        }
        for (size_t g=0; g<w.nblocks; ++g) {
          const size_t c0=g*w.bw, c1=std::min(p,c0+w.bw), dc=c1-c0, k=c1*(c1+1)/2;
          double* dst=product.data()+(c0*states+s0)*outer+i;
          if (ns==states) {
            gemm(count,dc*ns,k,panel.data(),blocks[g].data(),double(pass),dst,outer);
          } else {
            // A diagonal Fock contribution updates one strided RHS.
            gemm(count,dc,k,panel.data(),blocks[g].data(),0.,tmp.data(),count);
            for (size_t j=0; j<dc; ++j)
              for (size_t r=0; r<count; ++r) dst[j*states*outer+r]+=tmp[j*count+r];
          }
          if (direct && !pass) {
            const auto& d=*direct->plan;
            gemm(count,dc,k,panel.data(),d.blocks[g].w.data(),0.,tmp.data(),count);
            for (size_t j=0; j<dc; ++j)
              std::copy_n(tmp.data()+j*count,count,work.data()+d.rev[c0+j]*count);
          }
        }
        if (direct && !pass)
          direct4::add_rdm4_vjp_slab_hi_outer(panel.data(),work.data(),count,p,dots.data(),direct->out_p);
      }
    }
    for (size_t s=0; s<states; ++s)
      for (size_t i=0; i<outer; ++i)
        result[s*rows+start+i]+=factor*(scalar[s*outer+i]+w.zero[s]*ket[start+i]);
    gather_rows(ops,rows,p,states,start,outer,product.data(),factor,result);
  }
}

} // namespace csf_ci
