// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <src/util/cuda/resources.h>

namespace bagel { namespace gpu {struct CasDFLease;} namespace adc {
using std::size_t;
using Vector=std::vector<double>;

struct Input {
  size_t o,v,q,nao;
  // AO[mu,nu,Q], inverse metric square root, first non-frozen coefficient.
  const double *ao,*metric,*coeff;
  Vector gap,eps;
  int roots,limit,space,device;
  double tol,fraction;
  size_t host,device_cap;
  bool fast=false;
  std::string dump;
  gpu::CasDFLease* lease=nullptr;
};

struct Root {
  Vector x;
  double omega=0, residual=0, singles=0;
};
struct Result {
  std::vector<Root> roots;
  int iterations=0, matvecs=0;
  bool mixed=false;
  double corr=0, transform=0;
};

// A loss of definiteness or non-finite product in an inexact subspace
// permits one fresh native search within the original iteration budget.
struct SearchBreakdown : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Operator {
  virtual ~Operator()=default;
  // A provisional refresh must be followed by a native acceptance check.
  virtual bool refine(bool) { return false; }
  // Single-excitation Schur complement at omega; return squared doubles norm.
  virtual double apply(const double* x,double omega,double* y,bool exact)=0;
  // Two independent search directions. Each has its own resolvent shift.
  virtual bool block() const { return false; }
  virtual void apply2(const double* x1,double w1,double* y1,double& n1,
                      const double* x2,double w2,double* y2,double& n2) {
    n1=apply(x1,w1,y1,false);
    n2=apply(x2,w2,y2,false);
  }
  virtual Vector guess(const std::vector<int>& indices)=0;
};
void davidson(const Input&,Operator&,Result&);
void write_factors(const Input&,const double*,const double*,const double*);
bool solve_gpu(const Input&,Result&);
void restore_ao(const Input&,double*);
} }
