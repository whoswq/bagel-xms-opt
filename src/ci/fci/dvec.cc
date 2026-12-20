//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: dvec.cc
// Copyright (C) 2012 Quantum Simulation Technologies, Inc.
//
// Author: Toru Shiozaki <shiozaki@qsimulate.com>
// Maintainer: QSimulate
//
// This file is part of the BAGEL package.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
//

#include <stdexcept>
#include <src/ci/fci/dvec.h>
#ifdef BAGEL_CUDA
#include <climits>
#include <src/multi/casscf/cuda/ci/ci.h>
#include <src/multi/casscf/cuda/ci/spin.h>
#endif

using namespace std;
using namespace bagel;

template <typename DataType>
Dvector<DataType>::Dvector(shared_ptr<const Determinants> det, const size_t ij)
  : btas::Tensor3<DataType>(det->lenb(), det->lena(), ij), det_(det), lena_(det->lena()), lenb_(det->lenb()), ij_(ij) {
  zero();
  DataType* tmp = data();
  for (int i = 0; i != ij_; ++i, tmp += lenb_*lena_)
  dvec_.push_back(make_shared<Civector<DataType>>(det_, tmp));
}


template <typename DataType>
Dvector<DataType>::Dvector(const Dvector<DataType>& o) : btas::Tensor3<DataType>(o), det_(o.det_), lena_(o.lena_), lenb_(o.lenb_), ij_(o.ij_) {
  DataType* tmp = data();
  for (int i = 0; i != ij_; ++i, tmp += lenb_*lena_)
    dvec_.push_back(make_shared<Civector<DataType>>(det_, tmp));
}


template <typename DataType>
Dvector<DataType>::Dvector(const Dvector_base<Civector<DataType>>& o)
 : btas::Tensor3<DataType>(o.det()->lenb(), o.det()->lena(), o.ij()), det_(o.det()), lena_(o.det()->lena()), lenb_(o.det()->lenb()), ij_(o.ij()) {
  DataType* tmp = data();
  for (int i = 0; i != ij_; ++i, tmp += lenb_*lena_)
    dvec_.push_back(make_shared<Civector<DataType>>(det_, tmp));
  auto iter = dvec_.begin();
  for (auto& inp : o.dvec())
    **iter++ = *inp;
}


template <typename DataType>
Dvector<DataType>::Dvector(shared_ptr<const Civector<DataType>> e, const size_t ij)
  : btas::Tensor3<DataType>(e->lenb(), e->lena(), ij), det_(e->det()), lena_(e->lena()), lenb_(e->lenb()), ij_(ij) {
  DataType* tmp = data();
  for (int i = 0; i != ij; ++i, tmp += lenb_*lena_) {
    auto c = make_shared<Civector<DataType>>(det_, tmp);
    copy_n(e->data(), lenb_*lena_, c->data());
    dvec_.push_back(c);
  }
}


template <typename DataType>
vector<shared_ptr<const Civector<DataType>>> Dvector<DataType>::dvec(const vector<int>& conv) const {
  vector<shared_ptr<const Civector<DataType>>> out;
  auto c = conv.begin();
  for (auto& i : dvec_) {
    if (*c++ == 0) out.push_back(i);
    else out.push_back(nullptr);
  }
  return out;
}


template <typename DataType>
void Dvector<DataType>::set_det(shared_ptr<const Determinants> o) const {
  det_ = o;
  for_each(dvec_.begin(), dvec_.end(), [&o](CiPtr p){ p->set_det(o); });
}


template <typename DataType>
DataType Dvector<DataType>::dot_product(const Dvector<DataType>& other) const {
  return inner_product(dvec_.begin(), dvec_.end(), other.dvec_.begin(), DataType(0.0), plus<DataType>(), [](CiPtr p, CiPtr q){ return p->dot_product(q); });
}


template <typename DataType>
void Dvector<DataType>::ax_plus_y(const DataType a, const Dvector<DataType>& other) {
  transform(other.dvec_.begin(), other.dvec_.end(), dvec_.begin(), dvec_.begin(), [&a](CiPtr p, CiPtr q){ q->ax_plus_y(a, p); return q; });
}


template <typename DataType>
Dvector<DataType>& Dvector<DataType>::operator/=(const Dvector<DataType>& o) {
  assert(dvec().size() == o.dvec().size());
  transform(o.dvec_.begin(), o.dvec_.end(), dvec_.begin(), dvec_.begin(), [](CiPtr p, CiPtr q){ *q / *p; return q; });
  return *this;
}


template <typename DataType>
Dvector<DataType> Dvector<DataType>::operator/(const Dvector<DataType>& o) const {
  Dvector<DataType> out(*this);
  out /= o;
  return out;
}


template <typename DataType>
void Dvector<DataType>::scale(const DataType& a) {
  for_each(dvec_.begin(), dvec_.end(), [&a](CiPtr p){ p->scale(a); });
}


template <typename DataType>
void Dvector<DataType>::orthog(shared_ptr<const Dvector<DataType>> o) {
  if (o->ij() != ij())
    throw logic_error("Dvector<DataType>::orthog called inconsistently");
  transform(o->dvec_.begin(), o->dvec_.end(), dvec_.begin(), dvec_.begin(), [](CiPtr p, CiPtr q){ q->orthog(p); return q; });
}


template <typename DataType>
void Dvector<DataType>::project_out(shared_ptr<const Dvector<DataType>> o) {
  if (o->ij() != ij()) throw std::logic_error("Dvec::project_out called inconsistently");
  auto j = o->dvec().begin();
  for (auto& i : dvec())
    i->project_out(*j++);
}


template <typename DataType>
void Dvector<DataType>::project_out_all(shared_ptr<const Dvector<DataType>> o) {
  for (auto& i : dvec())
    for (auto& j : o->dvec())
      i->project_out(j);
}


template <typename DataType>
void Dvector<DataType>::synchronize() {
  for (auto& i : dvec_)
    i->synchronize();
}

template <typename DataType>
void Dvector<DataType>::rotate(std::shared_ptr<const Matrix> msrot) {
  // now coded in somewhat un-efficient manner
  Dvector<DataType> tmp(*this);
  const size_t detnumb = dvec().size();
  const size_t detsize = data(0)->size();
  for (size_t i = 0; i != detnumb; ++i) {
    for (size_t a = 0; a != detsize; ++a) {
      data(i)->data(a) = 0.0;
    }
  }
  for (size_t i = 0; i != detnumb; ++i) {
    for (size_t k = 0; k != detnumb; ++k) {
      for (size_t a = 0; a != detsize; ++a) {
        data(i)->data(a) += msrot->element(k, i) * tmp.data(k)->data(a);
      }
    }
  }
}


namespace {
template <typename T>
vector<double> device_spins(const Dvector<T>&) { return {}; }

#ifdef BAGEL_CUDA
vector<double> device_spins(const Dvec& vec) {
  auto* ci=gpu::active_ci();
  const auto det=vec.det();
  if (!ci || !det || det->norb()!=ci->active_size() || det->norb()<=0 ||
      !vec.ij() || vec.ij()>65535 || vec.ij()!=vec.dvec().size()) return {};
  const size_t na=det->lena(),nb=det->lenb(),n=det->norb();
  if (!na || !nb || na>INT_MAX/nb || max(na,nb)>INT_MAX/(n*n) ||
      na!=vec.lena() || nb!=vec.lenb()) return {};
  // Dvector normally owns consecutive columns. Its public column handles
  // may have been replaced, so verify the view before a single bulk copy.
  for (size_t s=0;s<vec.ij();++s)
    if (vec.data(s)->det()!=det || vec.data(s)->data()!=vec.data()+s*na*nb) return {};

  vector<int> maps((na+nb)*n*n,0);
  auto fill=[](const vector<DetMap>& list,size_t len,int* table) {
    for (const auto& t:list) {
      if (t.source>=len || t.target>=len || table[t.target] ||
          (t.sign!=1 && t.sign!=-1)) return false;
      table[t.target]=t.sign*int(t.source+1);
    }
    return true;
  };
  for (size_t i=0;i<n;++i)
    for (size_t j=0;j<n;++j) {
      const size_t p=i*n+j;
      if (!fill(det->phia(i,j),na,maps.data()+p*na) ||
          !fill(det->phib(j,i),nb,maps.data()+n*n*na+p*nb)) return {};
    }
  const double sz=.5*det->nspin();
  vector<double> result(vec.ij());
  gpu::ci_spin_expectations(na,nb,n*n,vec.ij(),sz*sz+sz+det->neleb(),
                            maps.data(),vec.data(),result.data());
  return result;
}
#endif
}

template <typename DataType>
void Dvector<DataType>::print(const double thresh) const {
  const auto spins=device_spins(*this);
  int j = 0;
  for (auto& iter : dvec_) {
    cout << endl << "     * ci vector, state " << setw(3) << j;
    if (is_same<DataType, double>::value)
      cout << ", <S^2> = " << setw(6) << setprecision(4) << (spins.empty() ? iter->spin_expectation() : spins[j]);
    cout << endl;
    iter->print(thresh);
    ++j;
  }
}

template <typename DataType>
void Dvector<DataType>::print(const bool sort) const {
  const auto spins=device_spins(*this);
  int j = 0;
  for (auto& iter : dvec_) {
    std::cout << std::endl << "     * ci vector, state " << std::setw(3) << j;
    if (is_same<DataType, double>::value)
      cout << ", <S^2> = " << setw(6) << setprecision(4) << (spins.empty() ? iter->spin_expectation() : spins[j]);
    std::cout << std::endl;
    iter->print(0.0, false);
    ++j;
  }
}


template <typename DataType>
shared_ptr<Dvector<DataType>> Dvector<DataType>::extract_state(const vector<int> input) const {
  auto out = make_shared<Dvector<DataType>>(det(), input.size());
  for (int i = 0; i != input.size(); ++i)
    copy_n(data(input[i])->data(), lenb_*lena_, out->data(i)->data());
    //out->data(i) = data(input[i])->copy();
  return out;
}


template class bagel::Dvector<double>;
template class bagel::Dvector<complex<double>>;

