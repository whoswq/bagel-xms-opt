// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "table_free_model.h"
#include <src/util/math/matrix.h>
#include <random>

namespace bagel::gpu {

// Match the spin-complete singles/doubles starting space used by the
// out-of-core Davidson prototype. The model only chooses starting vectors.
inline std::vector<double> table_free_singlet_guess(int n,int electrons,int states,const double* h,const double* v,double) {
  auto model=singlet_model(n,electrons,h,v);
  const int dim=model.rows.size();
  if (states<1 || states>dim) throw std::invalid_argument("Insufficient singlet model rank");
  Matrix basis(dim,dim);
  std::copy(model.matrix.begin(),model.matrix.end(),basis.data());
  double asym=0.,scale=0.;
  for (int j=0;j<dim;++j) for (int i=0;i<dim;++i) {
    const double d=basis(i,j)-basis(j,i);
    asym+=d*d;
    scale+=basis(i,j)*basis(i,j);
  }
  if (!std::isfinite(asym+scale) || asym>1.e-24*scale)
    throw std::runtime_error("Non-Hermitian singlet model");
  VectorB spectrum(dim);
  basis.diagonalize(spectrum);
  std::mt19937 gen(4711);
  std::normal_distribution<double> normal;
  for (int j=states;j<std::min(64,dim);++j) for (int s=0;s<states;++s) {
    const double a=.02*normal(gen);
    for (int i=0;i<dim;++i) basis(i,s)+=a*basis(i,j);
  }
  std::vector<double> result(model.dimension*states);
  for (int s=0;s<states;++s) {
    for (int pass=0;pass<2;++pass) for (int j=0;j<s;++j) {
      double dot=0.;
      for (int i=0;i<dim;++i) dot+=basis(i,j)*basis(i,s);
      for (int i=0;i<dim;++i) basis(i,s)-=dot*basis(i,j);
    }
    double norm=0.;
    for (int i=0;i<dim;++i) norm+=basis(i,s)*basis(i,s);
    if (!(norm>0.) || !std::isfinite(norm)) throw std::runtime_error("Singular CI model");
    for (int i=0;i<dim;++i) {
      basis(i,s)/=std::sqrt(norm);
      result[model.dimension*s+model.rows[i]]=basis(i,s);
    }
  }
  return result;
}

inline std::vector<double> table_free_guess(int n,int states,const double* h,const double* v,double core) {
  return table_free_singlet_guess(n,n,states,h,v,core);
}
}
