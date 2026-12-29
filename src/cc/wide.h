// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/f77.h>
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>

namespace bagel { namespace cc { namespace wide {
using std::size_t;

struct Data {
  size_t o,v,q,tile;
  const double *eps,*oooo,*ovoo,*ovov,*oovv,*fov,*foo,*fvv,*oo,*ov,*vv;
  bool oovv_packed=false;
};

// Closed-shell t(ij,ab) = t(ji,ba). Keep full virtual rectangles for
// i>j and only the lower virtual triangle for i==j.
inline size_t history_length(size_t o,size_t v) {
  const size_t x=o*v;
  return x+x*(x+1)/2;
}

// Only the pair of columns being replaced is dead during a residual.
inline size_t history_overlap(size_t o,size_t v,size_t scratch_words) {
  return std::min(2*history_length(o,v),scratch_words);
}

// Dense row-major submatrix with a possibly non-contiguous parent.
// Offset arithmetic always uses size_t. The LP64 interface sees only
// local sizes and leading dimensions.
struct Engine {
  struct Counters {
    size_t launches=0, cpu=0, h2d=0, d2h=0, reuse=0, mixed_panels=0;
    double flops=0;
  } stats;
  virtual ~Engine()=default;
  // The immutable integral transform and optional triples stay native.
  virtual void begin_ccsd(const Data&,int) {}
  virtual void begin_eom(const Data&,int) {}
  virtual int search_precision(int) { return 0; }
  virtual bool refine(double,double,bool) { return false; }
  virtual void end_ccsd() {}
  virtual bool device_residual() const { return false; }
  virtual void evaluate(const Data&,const double*,double*) {
    throw std::logic_error("Missing CCSD device residual");
  }
  // Return false before writing output if no device ladder fits.
  virtual bool ladder(const Data&,const double*,double*) { return false; }
  virtual bool packed_ladder(const double*,double*) { return false; }
  virtual bool mixed(const Data&,const double*,const double*,double*,double*,double*) { return false; }
  virtual void gemm(char ta,char tb,size_t m,size_t n,size_t k,double alpha,
                    const double* a,const double* b,double beta,double* c,
                    size_t lda=0,size_t ldb=0,size_t ldc=0) {
    if (!lda) lda=ta=='N' ? k : m;
    if (!ldb) ldb=tb=='N' ? n : k;
    if (!ldc) ldc=n;
    if (std::max({lda,ldb,ldc,m,n,k})>size_t(std::numeric_limits<int>::max()))
      throw std::length_error("CCSD wide GEMM needs a smaller tile");
    ++stats.cpu;
    dgemm_(&tb,&ta,n,m,k,alpha,b,ldb,a,lda,beta,c,ldc);
  }
};

// Two pinned staging lanes, each holding two input tiles and one result.
inline size_t staging(size_t side) { return 6*side*side; }
std::unique_ptr<Engine> make_cuda(int device,double fraction,size_t cap,size_t side);

} } }
