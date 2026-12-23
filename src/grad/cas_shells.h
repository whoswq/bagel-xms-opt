// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/math/cas_response.h>
#include <src/integral/cuda/df_gradient.h>
#include <algorithm>
#include <climits>
#include <functional>
#include <memory>
#include <vector>

namespace bagel { namespace cas_response {

// A metric pair is represented as a triple with a unit auxiliary dimension.
// The contraction reads both AO orders. Derivatives are stored in the order
// returned by the integral engine, after excluding dummy centers.
struct Tile {
  int a, i, j, na, ni, nj;
  int atom[3];
  size_t offset;
  double scale;
};

#ifdef BAGEL_CUDA
size_t shell_budget(double operations);
size_t gradient_budget(double operations);
void gradient_report(const gpu::GradientStats& stats, double operations,
                     const std::vector<double>& result, const double* reference);
bool shell_products(int naux, int nbas, int ncenter, const Tile* tiles, size_t count,
                    const double* packed, size_t words, const std::vector<const double*>& density,
                    double* products);

#ifndef __CUDACC__
class ShellBatch {
  size_t aux_, basis_, count_;
  int centers_;
  size_t tile_cap_=0, word_cap_=0, first_=0, end_=0, words_=0;
  std::unique_ptr<Tile[]> tiles_;
  std::unique_ptr<double[]> packed_, products_;
  std::vector<const double*> density_;
  std::function<Tile(size_t)> describe_;

  // Each tile stores all Cartesian derivatives, then one symmetric
  // density panel per target. No panel is needed by another batch.
  void prepare() {
    first_=end_;
    words_=0;
    while (end_<count_ && end_-first_<tile_cap_) {
      Tile t=describe_(end_);
      const size_t need=size_t(t.na)*t.ni*t.nj*(3*centers_+density_.size());
      if (need>word_cap_-words_) break;
      t.offset=words_;
      tiles_[end_-first_]=t;
      words_+=need;
      ++end_;
    }
  }

 public:
  template<class Descriptor, class Density>
  ShellBatch(size_t aux, size_t basis, int centers, size_t ntarget, size_t count,
             Descriptor describe, Density density)
      : aux_(aux), basis_(basis), count_(count), centers_(centers) {
    if (!enabled() || !count || !ntarget || !aux || !basis || aux>INT_MAX || basis>INT_MAX ||
        ntarget>INT_MAX) return;
    const size_t components=3*centers_;
    const size_t extra=(sizeof(Tile)+7)/8+components*ntarget;
    const size_t stride=components+ntarget;
    // Evaluate the work threshold once for the entire operator. Even
    // the final, short batch uses the same route as the first.
    if (!shell_budget(2.*aux*basis*basis*components*ntarget)) return;
    size_t total=0, largest=0;
    for (size_t i=0; i<count; ++i) {
      const Tile t=describe(i);
      const size_t width=size_t(t.na)*t.ni*t.nj;
      total+=width;
      largest=std::max(largest,width);
    }
    const size_t cap=shell_budget(2.*total*components*ntarget);
    if (cap<=extra || !largest || largest>(cap-extra)/stride) return;
    // Leave room for at least one entire shell, and bound both host
    // staging and device scratch even when the AO density exceeds VRAM.
    tile_cap_=std::min({count,(cap-largest*stride)/extra,std::max<size_t>(1,cap/(2*extra))});
    word_cap_=std::min(cap-tile_cap_*extra,std::min(total,cap)*stride);
    try {
      describe_=describe;
      tiles_.reset(new Tile[tile_cap_]);
      packed_.reset(new double[word_cap_]);
      products_.reset(new double[tile_cap_*components*ntarget]);
      density_.resize(ntarget);
      for (size_t k=0; k<ntarget; ++k) density_[k]=density(k);
      prepare();
    } catch (const std::bad_alloc&) {
      tiles_.reset();
      packed_.reset();
      products_.reset();
    }
  }

  explicit operator bool() const { return bool(tiles_); }
  size_t end() const { return end_; }
  void stop() { end_=0; }

  // Each OpenMP iteration writes a distinct shell range.
  template<class Atoms, class Integral>
  void pack(size_t index, const Atoms& atom, Integral& g) {
    Tile& t = tiles_[index-first_];
    double* p = packed_.get()+t.offset;
    int ctr = 0;
    const size_t width=size_t(t.na)*t.ni*t.nj;
    for (int c=0; c<4; ++c) {
      if (atom[c]<0) continue;
      t.atom[ctr++] = atom[c];
      for (int d=0; d<3; ++d, p+=width)
        std::copy_n(g.data(3*c+d),width,p);
    }
    for (const double* q : density_)
      for (int j=t.j; j<t.j+t.nj; ++j)
        for (int i=t.i; i<t.i+t.ni; ++i) {
          const double* x=q+t.a+aux_*(i+basis_*j);
          const double* y=q+t.a+aux_*(j+basis_*i);
          for (int a=0; a<t.na; ++a) *p++=x[a]+y[a];
        }
  }

  // Called only by the thread owning the response session.
  void accumulate(int atoms, double* gradient) {
    const bool success=shell_products(aux_,basis_,centers_,tiles_.get(),end_-first_,packed_.get(),
                                      words_,density_,products_.get());
    const double* v=products_.get();
    for (size_t k=0; k<density_.size(); ++k)
      for (size_t i=0; i<end_-first_; ++i) {
        const auto& t=tiles_[i];
        for (int c=0; c<centers_; ++c)
          for (int d=0; d<3; ++d)
            gradient[(k*atoms+t.atom[c])*3+d] += t.scale * *v++;
      }
    // shell_products already recovered this batch on a device error.
    // Subsequent shells can go straight through the original CPU loop.
    if (success) prepare();
    else tiles_.reset();
  }
};
#endif
#endif

} }  // namespace bagel::cas_response
