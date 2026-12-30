// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace bagel { namespace gpu {struct Blas;} namespace cc {
using std::size_t;
struct EomOptions {
  int roots=0, maxiter=80, space=32;
  double threshold=1.e-8;
};

struct Options {
  int maxiter, history;
  double threshold, norm_threshold;
  size_t host_bytes, device_bytes;
  double fraction;
  int device;
  bool gpu;
  int setup_moduli=0, iteration_moduli=0;
  EomOptions eom;
  bool cc3=false;
};

inline size_t pairs(size_t n) { return n*(n+1)/2; }

// Real spatial orbitals, chemists' ERIs, row-major. Relative offsets survive
// moving the immutable integral slab to another address space.
struct Layout {
  size_t o, v, q, x, n, I, P;
  size_t eps, oooo, ovoo, ovov, oovv, ovvv, fov, foo, fvv, vv, count;
  size_t oo=0, ov=0;
  Layout(size_t occupied, size_t virtuals, size_t aux, bool triples_feedback=false)
      : o(occupied), v(virtuals), q(aux), x(o*v), n(x+x*x), I(pairs(o)), P(pairs(v)) {
    // Limit individual dense tensors and BLAS leading dimensions to LP64.
    const size_t limit = std::numeric_limits<int>::max();
    if (!o || !v || !q || o>46340 || v>46340 || q>limit || n>limit ||
        o*o*o*o>limit || x*o*o>limit || x*v*v>limit || (o+v)*(o+v)>limit/q)
      throw std::length_error("CC dimensions outside the dense LP64 range");
    eps=0; oooo=o+v; ovoo=oooo+o*o*o*o; ovov=ovoo+x*o*o;
    oovv=ovov+x*x; ovvv=oovv+x*x; fov=ovvv+x*v*v;
    foo=fov+x; fvv=foo+o*o; vv=fvv+v*v; count=vv+v*v*q;
    if (triples_feedback && o>1 && v>1) {
      oo=count;
      ov=oo+o*o*q;
      count=ov+x*q;
    }
  }
};

struct EomResult {
  std::vector<double> omega, residual;
  int iterations=0, matvecs=0, moduli=0;
  bool gpu=false,host_vectors=false;
  double seconds=0;
};

struct Solution {
  std::vector<double> t;
  int iterations = 0;
  double corr = 0;
  bool gpu = false;
  bool triples_done = false;
  double triples_energy = 0, triples_seconds = 0;
  EomResult eom;
  double feedback_seconds=0;
};

bool dense_eom_fits(const Layout&,const Options&,size_t device_words=0,size_t overhead=0);
bool dense_eom_fits_gpu(const Layout&,const Options&);
void solve_eom_cpu(const Layout&, const Options&, const double*, Solution&);
void solve_cpu(const Layout&, const Options&, const double*, Solution&);
bool solve_gpu(const Layout&, const Options&, const double*, Solution&, bool do_t, gpu::Blas* prepared=nullptr);
void diis(int size, int slot, int depth, const double* gram, double* weights);

} }
