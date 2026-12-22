//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: nevpt2.cc
// Copyright (C) 2014 Quantum Simulation Technologies, Inc.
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

#include <src/pt2/nevpt2/nevpt2.h>
#include <src/scf/hf/fock.h>
#include <src/scf/dhf/dfock.h>
#include <src/mat1e/rel/relhcore.h>
#include <src/multi/casscf/cassecond.h>
#include <src/multi/zcasscf/zcassecond.h>
#include <src/ci/zfci/reljop.h>
#include <src/util/prim_op.h>
#include <src/util/parallel/resources.h>
#include <src/ci/fci/projected.h>
#include <src/pt2/mrpt/generated.h>
#include <src/pt2/nevpt2/projected.h>
#include <src/pt2/nevpt2/blocked.h>
#include <src/pt2/nevpt2/cuda/factors.h>
#include <src/casopt/pt2_handoff.h>
#include <src/casopt/context.h>
#include <chrono>
#include <sstream>

using namespace std;
using namespace bagel;

// Reference: C. Angeli, R. Cimiraglia, and J.-P. Malrieu, J. Chem. Phys. 117, 9138 (2002).
// Notations closely follow that in the reference

template<typename DataType>
NEVPT2<DataType>::NEVPT2(shared_ptr<const PTree> input, shared_ptr<const Geometry> g, shared_ptr<const Reference> ref) : Method(input, g, ref) {

  const int z2 = is_same<DataType,double>::value ? 1 : 2;

  // checks for frozen core
  const bool frozen = idata_->get<bool>("frozen", true);
  istate_ = idata_->get<int>("istate", 0);
  ncore_  = idata_->get<int>("ncore", (frozen ? geom_->num_count_ncore_only()/2 : 0))*z2;
  nfrozenvirt_ = idata_->get<int>("nfrozenvirt", 0)*z2;
  if (ncore_) cout << "    * freezing " << ncore_ << " orbital" << ((ncore_^1) ? "s" : "") << endl;

  // if three is a aux_basis keyword, we use that basis
  abasis_ = to_lower(idata_->get<string>("aux_basis", ""));
  norm_thresh_ = idata_->get<double>("norm_thresh", 1.0e-13);

  backend_ = to_lower(idata_->get<string>("nevpt2_opt.backend", "reference"));
  const auto ozaki=to_lower(idata_->get<string>("nevpt2_opt.ozaki","off"));
  if (ozaki=="auto") ozaki_=1;
  else if (ozaki=="prefer") ozaki_=2;
  else if (ozaki!="off") throw invalid_argument("nevpt2_opt.ozaki must be off, auto or prefer");
  const auto precision=to_lower(idata_->get<string>("nevpt2_opt.precision","fast"));
  if (precision!="fast" && precision!="fp64")
    throw invalid_argument("nevpt2_opt.precision must be fast or fp64");
  if (precision=="fp64") ozaki_=0;
  if (idata_->get_child_optional("nevpt2_opt.device") && idata_->get<int>("nevpt2_opt.device")<0)
    throw invalid_argument("invalid nevpt2_opt.device");
  if (idata_->get_child_optional("nevpt2_opt.ozaki_moduli")) {
    const int count=idata_->get<int>("nevpt2_opt.ozaki_moduli");
    if (count<12 || count>20) throw invalid_argument("nevpt2_opt.ozaki_moduli must be between 12 and 20");
  }
  profile_ = idata_->get<bool>("nevpt2_opt.profile", false);
  verify_ = idata_->get<bool>("nevpt2_opt.verify", false);
  if (backend_!="reference" && backend_!="blocked" && backend_!="projected" && backend_!="cuda")
    throw invalid_argument("nevpt2_opt.backend must be reference, blocked, projected or cuda");
  if (backend_!="reference" && (z2!=1 || mpi__->size()!=1)) {
    cout << "    * NEVPT2 fallback to reference for complex data or multiple ranks" << endl;
    backend_="reference";
  }
  optimized_=backend_!="reference";
  projected_=backend_=="projected" || backend_=="cuda";
  if (optimized_ && (!std::isfinite(norm_thresh_) || norm_thresh_<0.))
    throw invalid_argument("invalid NEVPT2 norm threshold");
  if ((idata_->get_child_optional("nevpt2_opt.tile") && idata_->get<int>("nevpt2_opt.tile")<0) ||
      (idata_->get_child_optional("nevpt2_opt.device_mib") && idata_->get<int>("nevpt2_opt.device_mib")<0))
    throw invalid_argument("negative NEVPT2 tile or device memory limit");

  // starting up
  {
    init_reference();

    nclosed_ = ref_->nclosed()*z2 - ncore_;
    nact_    = ref_->nact()*z2;
    nvirt_   = ref_->nvirt()*z2 - nfrozenvirt_;

    if (ncore_<0 || nclosed_<0 || nfrozenvirt_<0) throw invalid_argument("invalid NEVPT2 frozen space");
    if (nclosed_+nact_ < 1) throw runtime_error("no correlated orbitals");
    if (nact_ < 1)          throw runtime_error("no active orbitals");
    if (nvirt_ < 1)         throw runtime_error("no virtual orbitals");
    if (istate_ < 0 || istate_ >= ref_->nstate())
      throw runtime_error("invalid state requested");
  }

  cout << endl << "  === DF-NEVPT2 calculation ===" << endl << endl;
}


template<>
void NEVPT2<double>::init_reference() {
  if (!ref_ || ref_->nact() == 0) {
    auto casscf = make_shared<CASSecond>(idata_, geom_, ref_);
    casscf->compute();
    ref_ = casscf->conv_to_ref();
  }

  gaunt_ = false;
  breit_ = false;
}


template<>
void NEVPT2<complex<double>>::init_reference() {
  if (!dynamic_pointer_cast<const RelReference>(ref_) || ref_->nact() == 0) {
    auto casscf = make_shared<ZCASSecond>(idata_, geom_, ref_);
    casscf->compute();
    ref_ = casscf->conv_to_ref();
  }

  auto ref = dynamic_pointer_cast<const RelReference>(ref_);
  gaunt_ = ref->gaunt();
  breit_ = ref->breit();
}


template<>
shared_ptr<Matrix> NEVPT2<double>::compute_fock(shared_ptr<const Geometry> cgeom, shared_ptr<const Matrix> hcore,
                                                const MatView coeff, const double scale_exch, const double scale_coulomb) {
  return make_shared<Fock<1>>(cgeom, hcore, nullptr, coeff, /*store_half*/false, /*rhf*/true, scale_exch, scale_coulomb);
}


template<>
shared_ptr<ZMatrix> NEVPT2<complex<double>>::compute_fock(shared_ptr<const Geometry> cgeom, shared_ptr<const ZMatrix> hcore,
                                                          const ZMatView coeff, const double scale_exch, const double scale_coulomb) {
  return make_shared<DFock>(cgeom, hcore, coeff, gaunt_, breit_, /*store_half*/false, /*robust*/breit_, scale_exch, scale_coulomb);
}


template<>
shared_ptr<const Matrix> NEVPT2<double>::coeff() const {
  return ref_->coeff();
}


template<>
shared_ptr<const ZMatrix> NEVPT2<complex<double>>::coeff() const {
  return dynamic_pointer_cast<const RelReference>(ref_)->relcoeff()->block_format();
}


template<>
tuple<shared_ptr<Matrix>,VectorB> NEVPT2<double>::remove_core(shared_ptr<const Matrix> in, const VectorB& o) const {
  shared_ptr<Matrix> out = in->slice_copy(ncore_, in->mdim());
  VectorB ov(in->mdim()-ncore_);
  copy(o.begin()+ncore_, o.end(), ov.begin());
  return tie(out, ov);
}


template<>
tuple<shared_ptr<ZMatrix>,VectorB> NEVPT2<complex<double>>::remove_core(shared_ptr<const ZMatrix> in, const VectorB& o) const {
  assert(in->mdim()%2 == 0 && ncore_%2 == 0);
  const int n = (in->mdim()-ncore_)/2;
  auto out = make_shared<ZMatrix>(in->ndim(), in->mdim()-ncore_, in->localized());
  out->copy_block(0, 0, in->ndim(), n, in->slice(ncore_/2, ncore_/2 + n));
  out->copy_block(0, n, in->ndim(), n, in->slice(ncore_+n, ncore_ + 2*n));

  VectorB ov(n*2);
  for (int i = 0; i != n; ++i) {
    ov(i) = o(i+ncore_/2);
    ov(i+n) = o(i+ncore_+n);
  }
  return tie(out, ov);
}


template<>
tuple<shared_ptr<Matrix>,VectorB> NEVPT2<double>::remove_frozenvirt(shared_ptr<const Matrix> in, const VectorB& o) const {
  shared_ptr<Matrix> out = in->slice_copy(0, in->mdim()-nfrozenvirt_);
  VectorB ov(in->mdim()-nfrozenvirt_);
  copy_n(o.begin(), ov.size(), ov.begin());
  return tie(out, ov);
}


template<>
tuple<shared_ptr<ZMatrix>,VectorB> NEVPT2<complex<double>>::remove_frozenvirt(shared_ptr<const ZMatrix> in, const VectorB& o) const {
  assert(in->mdim()%2 == 0 && nfrozenvirt_%2 == 0);
  const int n = (in->mdim()-nfrozenvirt_)/2;
  auto out = make_shared<ZMatrix>(in->ndim(), in->mdim()-nfrozenvirt_, in->localized());
  out->copy_block(0, 0, in->ndim(), n, in->slice(0, n));
  out->copy_block(0, n, in->ndim(), n, in->slice(in->mdim()/2, in->mdim()/2+n));

  cout << "    * truncating virtuals: " << setw(20) << setprecision(10) << o(n) << endl;
  assert(abs(o(n)-o(in->mdim()/2+n)) < 1.0e-8);

  VectorB ov(n*2);
  for (int i = 0; i != n; ++i) {
    ov(i) = o(i);
    ov(i+n) = o(i+in->mdim()/2);
  }
  return tie(out, ov);
}


template<>
tuple<shared_ptr<DFDistT>, shared_ptr<DFDistT>, shared_ptr<DFDistT>, shared_ptr<DFDistT>>
  NEVPT2<double>::compute_full_nevpt2(shared_ptr<const Geometry> cgeom, shared_ptr<const Matrix> ccoeff, shared_ptr<const Matrix> acoeff,
                                       shared_ptr<const Matrix> vcoeff, shared_ptr<const Matrix> coeffall, const bool, const bool) const {
  shared_ptr<DFDistT> fullvi, fullax, fullvi2, fullax2;
  if (nclosed_) {
    // this is now (naux, nvirt_, nclosed_), distributed by nvirt_*nclosed_. Always naux*nvirt_ block is localized to one node
    shared_ptr<const DFHalfDist> half = cgeom->df()->compute_half_transform(ccoeff);
    shared_ptr<DFFullDist> full = half->compute_second_transform(vcoeff)->apply_J()->swap();
    auto dist = make_shared<StaticDist>(full->nocc1()*full->nocc2(), mpi__->size(), full->nocc1());
    fullvi = make_shared<DFDistT>(full, dist);
    fullvi->discard_df();
    assert(fullvi->nblocks() == 1);
  }
  {
    shared_ptr<const DFHalfDist> halfa = cgeom->df()->compute_half_transform(acoeff);
    shared_ptr<DFFullDist> full = halfa->compute_second_transform(coeffall)->apply_J();
    auto dist = make_shared<StaticDist>(full->nocc1()*full->nocc2(), mpi__->size());
    fullax = make_shared<DFDistT>(full, dist);
    fullax->discard_df();
    assert(fullax->nblocks() == 1);
  }
  return tie(fullvi, fullax, fullvi2, fullax2); // fullvi2 and fullax2 are dummy
}


template<>
tuple<shared_ptr<ListRelDFFullT>, shared_ptr<ListRelDFFullT>, shared_ptr<ListRelDFFullT>, shared_ptr<ListRelDFFullT>>
  NEVPT2<complex<double>>::compute_full_nevpt2(shared_ptr<const Geometry> cgeom, shared_ptr<const ZMatrix> ccoeff, shared_ptr<const ZMatrix> acoeff,
                                               shared_ptr<const ZMatrix> vcoeff, shared_ptr<const ZMatrix> coeffall, const bool gaunt ,const bool breit) const {
  shared_ptr<ListRelDFFullT> fullvi, fullax, fullvi2, fullax2;
  if (nclosed_) {
    // this is now (naux, nvirt_, nclosed_), distributed by nvirt_*nclosed_. Always naux*nvirt_ block is localized to one node
    list<shared_ptr<RelDFHalf>> half, half2;
    tie(half, half2) = RelJop::compute_half(cgeom, ccoeff, gaunt, breit);
    {
      shared_ptr<ListRelDFFull> full = RelJop::compute_full(vcoeff, half, /*appj*/true)->swap();
      auto dist = make_shared<StaticDist>(full->nocc1()*full->nocc2(), mpi__->size(), full->nocc1());
      fullvi = make_shared<ListRelDFFullT>(full, dist);
      fullvi->discard_df();
    }
    if (breit) {
      shared_ptr<ListRelDFFull> full = RelJop::compute_full(vcoeff, half2, /*appj*/false)->swap();
      auto dist = make_shared<StaticDist>(full->nocc1()*full->nocc2(), mpi__->size(), full->nocc1());
      fullvi2 = make_shared<ListRelDFFullT>(full, dist);
      fullvi2->discard_df();
    }
  }
  {
    list<shared_ptr<RelDFHalf>> half, half2;
    tie(half, half2) = RelJop::compute_half(cgeom, acoeff, gaunt, breit);
    {
      shared_ptr<ListRelDFFull> full = RelJop::compute_full(coeffall, half, /*appj*/true);
      auto dist = make_shared<StaticDist>(full->nocc1()*full->nocc2(), mpi__->size());
      fullax = make_shared<ListRelDFFullT>(full, dist);
      fullax->discard_df();
    }
    if (breit) {
      shared_ptr<ListRelDFFull> full = RelJop::compute_full(coeffall, half2, /*appj*/false);
      auto dist = make_shared<StaticDist>(full->nocc1()*full->nocc2(), mpi__->size());
      fullax2 = make_shared<ListRelDFFullT>(full, dist);
      fullax2->discard_df();
    }
  }
  return tie(fullvi, fullax, fullvi2, fullax2);
}


namespace bagel {

template<typename DataType>
struct NEVView;
/// Data class for NEVPT2. One matrix or three matrices dependent on DataType.
template<typename DataType>
struct NEVMat {
  using MatType  = typename conditional<is_same<DataType,double>::value, Matrix, ZMatrix>::type;
  using ViewType = typename conditional<is_same<DataType,double>::value, MatView, ZMatView>::type;

  map<int,shared_ptr<const MatType>> data_, data2_, data3_;
  map<int,shared_ptr<const MatType>> data() const { return data_; }
  map<int,shared_ptr<const MatType>> data2() const { return data2_; }
  map<int,shared_ptr<const MatType>> data3() const { return data3_; }

  NEVMat(map<int,shared_ptr<const MatType>> in, map<int,shared_ptr<const MatType>> in2, map<int,shared_ptr<const MatType>> in3)
    : data_(in), data2_(in2), data3_(in3) {
  }
  NEVView<DataType> slice(const int i, const int j) const {
    map<int,shared_ptr<const ViewType>> dat, dat2, dat3;
    for (auto& k : data_)
      dat.emplace(k.first, make_shared<ViewType>(k.second->slice(i,j)));
    for (auto& k : data2_)
      dat2.emplace(k.first, make_shared<ViewType>(k.second->slice(i,j)));
    for (auto& k : data3_)
      dat3.emplace(k.first, make_shared<ViewType>(k.second->slice(i,j)));
    return NEVView<DataType>(dat, dat2, dat3);
  }
};

template<typename DataType>
struct NEVView {
  using MatType  = typename conditional<is_same<DataType,double>::value, Matrix, ZMatrix>::type;
  using ViewType = typename conditional<is_same<DataType,double>::value, MatView, ZMatView>::type;

  map<int,shared_ptr<const ViewType>> data_, data2_, data3_;
  map<int,shared_ptr<const ViewType>> data() const { return data_; }
  map<int,shared_ptr<const ViewType>> data2() const { return data2_; }
  map<int,shared_ptr<const ViewType>> data3() const { return data3_; }

  NEVView(const NEVMat<DataType>& in) {
    for (auto& i : in.data())
      data_.emplace(i.first, make_shared<ViewType>(*i.second));
    for (auto& i : in.data2())
      data2_.emplace(i.first, make_shared<ViewType>(*i.second));
    for (auto& i : in.data3())
      data3_.emplace(i.first, make_shared<ViewType>(*i.second));
  }
  NEVView(map<int,shared_ptr<const ViewType>> in, map<int,shared_ptr<const ViewType>> in2, map<int,shared_ptr<const ViewType>> in3)
    : data_(in), data2_(in2), data3_(in3) {
  }
};

}


template<typename DataType>
typename conditional<is_same<DataType,double>::value, Matrix, ZMatrix>::type
  compute_mat(const NEVView<DataType>& a, const NEVView<DataType>& b, const bool conjg = false) {

  using MatType = typename conditional<is_same<DataType,double>::value, Matrix, ZMatrix>::type;
  using ViewType = typename conditional<is_same<DataType,double>::value, MatView, ZMatView>::type;

  auto multiply_tn = [](const double fac, const ViewType a, const ViewType b, ViewType c, const bool conj) {
    btas::contract(fac, a, {0,1}, b, {0,2}, 1.0, c, {1,2}, conj, false);
  };

  map<int,shared_ptr<const ViewType>> ad = a.data();
  map<int,shared_ptr<const ViewType>> bd = b.data();
  map<int,shared_ptr<const ViewType>> ad2 = a.data2();
  map<int,shared_ptr<const ViewType>> bd2 = b.data2();
  map<int,shared_ptr<const ViewType>> ad3 = a.data3();
  map<int,shared_ptr<const ViewType>> bd3 = b.data3();

  assert(ad.size() == bd.size() && ad2.size() == bd2.size() && ad3.size() == bd3.size());

  MatType out(ad.begin()->second->mdim(), bd.begin()->second->mdim(), true);

  for (auto& i : ad)
    for (auto& j : bd) {
      assert(i.first == j.first);
      multiply_tn(1.0, *i.second, *j.second, out, conjg);
    }

  if (!ad2.empty() && !ad3.empty()) {
    assert(!bd2.empty() && !bd3.empty());
    for (auto i : ad2)
      for (auto j : bd3)
        if (i.first == j.first)
          multiply_tn(-0.25, *i.second, *j.second, out, conjg);
    for (auto i : ad3)
      for (auto j : bd2)
        if (i.first == j.first)
          multiply_tn(-0.25, *i.second, *j.second, out, conjg);
  } else if (!ad2.empty()) {
    assert(!bd2.empty());
    for (auto i : ad2)
      for (auto j : bd2)
        if (i.first == j.first)
          multiply_tn(-1.0, *i.second, *j.second, out, conjg);
  }
  return out;
}


template<>
tuple<map<int,shared_ptr<const Matrix>>,map<int,shared_ptr<const Matrix>>,map<int,shared_ptr<const Matrix>>>
  NEVPT2<double>::slice_ax(shared_ptr<const DFDistT> full) const {

  shared_ptr<const Matrix> fullm = full->replicate();
  shared_ptr<Matrix> tmp;
  if (nclosed_)
    tmp = fullm->slice_copy(0, nact_*nclosed_);
  shared_ptr<const Matrix> aa = fullm->slice_copy(nact_*nclosed_, nact_*(nclosed_+nact_));
  shared_ptr<const Matrix> av = fullm->slice_copy(nact_*(nclosed_+nact_), nact_*(nclosed_+nact_+nvirt_));

  using MapType = map<int,shared_ptr<const Matrix>>;
  return make_tuple(MapType{{0,tmp}}, MapType{{0,aa}}, MapType{{0,av}});
}


template<>
tuple<map<int,shared_ptr<const ZMatrix>>,map<int,shared_ptr<const ZMatrix>>,map<int,shared_ptr<const ZMatrix>>>
  NEVPT2<complex<double>>::slice_ax(shared_ptr<const ListRelDFFullT> full) const {

  map<int,shared_ptr<const ZMatrix>> ac, aa, av;
  for (auto& inp : *full) {
    const int alpha = inp->basis()->alpha_comp();

    shared_ptr<const ZMatrix> fullm = inp->replicate();
    shared_ptr<ZMatrix> tmp;
    if (nclosed_) {
      tmp = fullm->slice_copy(0, nact_*nclosed_);
      blas::conj_n(tmp->data(), tmp->size());
    }
    ac.emplace(alpha, tmp);
    aa.emplace(alpha, fullm->slice_copy(nact_*nclosed_, nact_*(nclosed_+nact_)));
    av.emplace(alpha, fullm->slice_copy(nact_*(nclosed_+nact_), nact_*(nclosed_+nact_+nvirt_)));
  }
  return make_tuple(ac, aa, av);
}


template<>
tuple<map<int,shared_ptr<MP2Cache_<double>>>,
      map<int,shared_ptr<MP2Cache_<double>>>,
      map<int,shared_ptr<MP2Cache_<double>>>>
  NEVPT2<double>::set_up_cache(shared_ptr<const Geometry> cgeom, shared_ptr<DFType> fullvi, shared_ptr<DFType> fullvi2, shared_ptr<DFType> fullvi3,
                               vector<vector<tuple<int,int,MP2Tag<double>,MP2Tag<double>>>> tasks) const {

  map<int,shared_ptr<MP2Cache_<double>>> cache, cache2, cache3;
  // caching for non-rel/Coulomb
  cache.emplace(0, make_shared<MP2Cache_<double>>(cgeom->naux(), nclosed_, nvirt_, fullvi, tasks));
  return make_tuple(cache, cache2, cache3);
}


template<>
tuple<map<int,shared_ptr<MP2Cache_<complex<double>>>>,
      map<int,shared_ptr<MP2Cache_<complex<double>>>>,
      map<int,shared_ptr<MP2Cache_<complex<double>>>>>
  NEVPT2<complex<double>>::set_up_cache(shared_ptr<const Geometry> cgeom, shared_ptr<DFType> fullvi, shared_ptr<DFType> fullvi2, shared_ptr<DFType> fullvi3,
                                        vector<vector<tuple<int,int,MP2Tag<complex<double>>,MP2Tag<complex<double>>>>> tasks) const {

  map<int,shared_ptr<MP2Cache_<complex<double>>>> cache, cache2, cache3;
  // caching for non-rel/Coulomb
  for (auto& i : *fullvi)
    cache.emplace(i->basis()->alpha_comp(), make_shared<MP2Cache_<complex<double>>>(cgeom->naux(), nclosed_, nvirt_, i, tasks));
  // caching for Gaunt
  if (fullvi2) {
    for (auto& i : *fullvi2)
      cache2.emplace(i->basis()->alpha_comp(), make_shared<MP2Cache_<complex<double>>>(cgeom->naux(), nclosed_, nvirt_, i, tasks));
  }
  // caching for Breit
  if (fullvi3) {
    for (auto& i : *fullvi3)
      cache3.emplace(i->basis()->alpha_comp(), make_shared<MP2Cache_<complex<double>>>(cgeom->naux(), nclosed_, nvirt_, i, tasks));
  }
  return make_tuple(cache, cache2, cache3);
}


namespace {
// The real-only code is reached after the constructor's scalar/rank check.
inline double* real_ptr(double* x) { return x; }
inline const double* real_ptr(const double* x) { return x; }
template<typename T> double* real_ptr(T*) { throw logic_error("real NEVPT2 data required"); }
inline const double* real_vi(const shared_ptr<DFDistT>& x) { return x ? x->data() : nullptr; }
inline const double* real_vi(const shared_ptr<ListRelDFFullT>&) { throw logic_error("real NEVPT2 DF data required"); }

template<class Mat>
void check_tensor(const char* name, const Mat& a, const Mat& b) {
  double aa=0., bb=0., dd=0.;
  for (size_t i=0;i<a.size();++i) {
    aa+=std::norm(a.data()[i]);
    bb+=std::norm(b.data()[i]);
    dd+=std::norm(a.data()[i]-b.data()[i]);
  }
  const double relative=1.e-12*sqrt(max(aa,bb));
  const double tol=max(1.e-12,relative);
  ostringstream msg;
  msg << setprecision(17) << "NEVPT2_CHECK name=" << name << " frobenius=" << sqrt(dd) << " tolerance=" << tol << " abs_fallback=" << (sqrt(dd)>relative && sqrt(dd)<=tol);
  cout << msg.str() << endl;
  if (!isfinite(aa+bb+dd) || !(sqrt(dd)<=tol)) throw runtime_error(msg.str());
}
}

template<> void NEVPT2<double>::compute_projected() {
  if (!ref_->ciwfn() || !ref_->ciwfn()->civectors()) throw runtime_error("missing NEVPT2 CI vectors");
  ProjectedFCI fci(ref_->ciwfn());
  shared_ptr<RDM<3>> r3;
  tie(r3,gram_)=fci.nevpt2_gram(istate_,*ref_->rdm2(istate_),*ints2_,idata_,profile_,ozaki_);
  const int n=nact_;
  auto tmp=make_shared<Matrix>(n*n*n,n*n*n,true);
  sort_indices<0,2,4,1,3,5,0,1,1,1>(r3->data(),tmp->data(),n,n,n,n,n,n);
  rdm3_=tmp;
}
template<> void NEVPT2<complex<double>>::compute_projected() { throw logic_error("real NEVPT2 reference required"); }

template<typename DataType>
void NEVPT2<DataType>::compute() {
  using Clock=chrono::steady_clock;
  const auto start=Clock::now();
  auto elapsed=[&](){return chrono::duration<double>(Clock::now()-start).count();};
  double rdm_time=0., external_time=0.;

  Timer timer;

  const double fac2 = is_same<DataType,double>::value ? 2.0 : 1.0;
  shared_ptr<const Geometry> cgeom;
  // first compute half transformed integrals
  if (abasis_.empty()) {
    cgeom = geom_;
  } else {
    auto info = make_shared<PTree>(); info->put("df_basis", abasis_);
    cgeom = make_shared<Geometry>(*geom_, info, false);
  }
  if (!is_same<DataType,double>::value)
    cgeom = cgeom->relativistic(gaunt_);

  // A packed store is valid only for this geometry, metric and scalar type.
  auto* transfer=casopt::PT2Handoff::current();
  auto* packed=(optimized_ && transfer && casopt::accepts_packed(*idata_) &&
                transfer->packed.ready && transfer->packed.owner_df==cgeom->df().get())
               ? &transfer->packed : nullptr;
  if (optimized_ && !packed && cgeom->df()->block().empty())
    throw runtime_error("NEVPT2 has no compatible packed or host DF integrals");
  casopt::ScopedPackedDFGuard packed_guard(packed);
  if (!packed && profile_ && idata_->get<bool>("nevpt2_opt.reuse_df",false))
    cout << "NEVPT2_HANDOFF store=host" << endl;

  // coefficients -- will be updated later
  shared_ptr<MatType> ccoeff = nclosed_ ? coeff()->slice_copy(0, ncore_+nclosed_) : nullptr;
  shared_ptr<MatType> vcoeff = nvirt_   ? coeff()->slice_copy(ncore_+nclosed_+nact_, ncore_+nclosed_+nact_+nvirt_+nfrozenvirt_) : nullptr;

  shared_ptr<const MatType> acoeff = coeff()->slice_copy(ncore_+nclosed_, ncore_+nclosed_+nact_);

  // obtain particle RDMs
  compute_rdm();
  if (!projected_) {
    compute_asrdm();
    compute_hrdm();
  }
  const double pre_fock=elapsed();
  rdm_time=pre_fock;

  timer.tick_print("RDMs, hole RDMs, others ");

  /////////////////////////////////////////////////////////////////////////////////////
  // make canonical orbitals in closed and virtual subspaces
  VectorB veig(nvirt_+nfrozenvirt_);
  VectorB oeig(ncore_+nclosed_);
  shared_ptr<MatType> coeffall;
  // fock
  shared_ptr<const MatType> fock;
  // core fock
  shared_ptr<const MatType> fock_c;
  // heff_p in active
  shared_ptr<const MatType> fock_p;
  // heff_h in active (active treated as closed)
  shared_ptr<const MatType> fock_h;
  {
    // * core Fock operator
    shared_ptr<const MatType> hcore = make_shared<typename conditional<is_same<DataType,double>::value,Hcore,RelHcore>::type>(cgeom);
    shared_ptr<const MatType> ofockao = (nclosed_+ncore_) ?  compute_fock(cgeom, hcore, coeff()->slice(0, ncore_+nclosed_)) : hcore;
    // * active Fock operator
    // first make a weighted coefficient
    MatType rdm1_mat(*rdm1_->get_conjg());
    rdm1_mat.sqrt();
    rdm1_mat.delocalize();
    const MatType acoeffw(*acoeff * (1.0/sqrt(fac2)) * rdm1_mat);
    auto fockao = compute_fock(cgeom, ofockao, acoeffw);
    // MO Fock
    if (nclosed_) {
      DiagType omofock(*ccoeff % *fockao * *ccoeff);
      omofock.diagonalize(oeig);
      *ccoeff *= omofock;
      // invoking frozen core
      if (ncore_)
        tie(ccoeff, oeig) = remove_core(ccoeff, oeig);
    } {
      DiagType vmofock(*vcoeff % *fockao * *vcoeff);
      vmofock.diagonalize(veig);
      *vcoeff *= vmofock;
      // invoking frozen virtual
      if (nfrozenvirt_)
        tie(vcoeff, veig) = remove_frozenvirt(vcoeff, veig);
    }
    coeffall = make_shared<MatType>(acoeff->ndim(), nclosed_+nact_+nvirt_);
    if (nclosed_)
      coeffall->copy_block(0, 0           , ccoeff->ndim(), nclosed_, ccoeff);
    coeffall->copy_block(0, nclosed_      , acoeff->ndim(), nact_   , acoeff);
    coeffall->copy_block(0, nclosed_+nact_, vcoeff->ndim(), nvirt_  , vcoeff);

    fockact_   = make_shared<MatType>(*acoeff % *fockao  * *acoeff);
    fockact_c_ = make_shared<MatType>(*acoeff % *ofockao * *acoeff);
    fockact_->localize();
    fockact_c_->localize();

    fock   = make_shared<MatType>(*coeffall % *fockao  * *coeffall);
    fock_c = make_shared<MatType>(*coeffall % *ofockao * *coeffall);

    // h'eff (only exchange in the active space)
    if (!optimized_) {
      auto fockao_p = compute_fock(cgeom, ofockao, *acoeff*(1.0/sqrt(2.0)), 1.0, 0.0); // only exchange
      fockact_p_ = make_shared<MatType>(*acoeff % *fockao_p * *acoeff);
      fockact_p_->localize();
      fock_p = make_shared<MatType>(*coeffall % *fockao_p * *coeffall);
    }

    // h''eff (treat active orbitals as closed)
    auto fockao_h = compute_fock(cgeom, ofockao, *acoeff);
    fockact_h_ = make_shared<MatType>(*acoeff % *fockao_h * *acoeff);
    fockact_h_->localize();
    fock_h = make_shared<MatType>(*coeffall % *fockao_h * *coeffall);
  }
  const double post_fock=elapsed();
  timer.tick_print("Fock computation");

  /////////////////////////////////////////////////////////////////////////////////////
  // compute transformed integrals

  // used later to determine the cache size
  size_t memory_size = optimized_ ? 0 : cgeom->df()->block(0)->size();
  mpi__->broadcast(&memory_size, 1, 0);

  // this will be used in MP2Cache
  shared_ptr<DFType> fullvi, fullvi2, fullvi3;
  // this will be locally stored
  shared_ptr<const NEVMat<DataType>> fullav, fullai, fullaa;
  gpu::Nevpt2Factors device;
  vector<double> vi, x0, y0;
  {
    map<int, shared_ptr<const MatType>> fullav1, fullav2, fullav3;
    map<int, shared_ptr<const MatType>> fullai1, fullai2, fullai3;
    map<int, shared_ptr<const MatType>> fullaa1, fullaa2, fullaa3;

    if (packed) {
      const int n=packed->n,q=packed->q,c=nclosed_,a=nact_,v=nvirt_,k=c+a,m=k+v;
      const size_t nax=size_t(q)*a*m, nvi=size_t(q)*c*v;
      vector<double> ax(nax);
      const auto* columns=real_ptr(coeffall->data());
      if (packed->device) {
#ifdef BAGEL_CUDA
        // Keep the large VI panel on device when the reduced projections
        // fit in its existing scratch. CPU-only consumers need VI itself.
        if (backend_=="cuda" && c && a*a<=q) {
          x0.resize(size_t(a)*a*c*v);
          y0.resize(x0.size());
        }
        device=gpu::finish_nevpt2_df(*packed->device,c,a,v,columns,ax.data(),
                                     x0.empty() ? nullptr : x0.data(), y0.empty() ? nullptr : y0.data());
        if (c && x0.empty()) {
          vi.resize(nvi);
          device.download_vi(vi.data());
        }
#else
        throw logic_error("CUDA handoff in CPU build");
#endif
      } else {
        // Transform only the occupied/active columns of the whitened
        // triangle. Finish both second transforms directly into VI and AX.
        vector<double> half(size_t(q)*n*max(a,c));
        if (c) {
          vi.resize(nvi);
          packed->half_transform(columns,n,c,32,half.data());
          const int tile=min(v,max(1,int(nevpt2_projected::l2_bytes()/(sizeof(double)*size_t(q)*c))));
          vector<double> cv(size_t(q)*c*tile);
          for (int start=0;start<v;start+=tile) {
            const int count=min(v-start,tile);
            dgemm_("N","N",q*c,count,n,1.,half.data(),q*c,columns+size_t(n)*(k+start),n,0.,cv.data(),q*c);
            for (int i=0;i<c;++i)
              for (int r=0;r<count;++r)
                copy_n(cv.data()+size_t(q)*(i+c*r),q,vi.data()+size_t(q)*(start+r+v*i));
          }
        }
        packed->half_transform(columns+size_t(n)*c,n,a,32,half.data());
        dgemm_("N","N",q*a,m,n,1.,half.data(),q*a,columns,n,0.,ax.data(),q*a);
      }
      if (profile_) cout << "NEVPT2_HANDOFF store=" << (packed->device ? "device" : "cpu")
                         << " ao_bytes=" << packed->m*q*sizeof(double)
                         << " host_ao=" << !cgeom->df()->block().empty()
                         << " retained_bytes=" << device.bytes << " vi_download=" << (vi.size()*sizeof(double))
                         << " reduced=" << !x0.empty() << endl;
      packed->release();
      auto extract=[&](int start,int cols) {
        auto out=make_shared<MatType>(q,a*cols,true);
        copy_n(ax.data()+size_t(q)*a*start,size_t(q)*a*cols,real_ptr(out->data()));
        return out;
      };
      fullai1.emplace(0,c ? extract(0,c) : nullptr);
      fullaa1.emplace(0,extract(c,a));
      fullav1.emplace(0,extract(k,v));
    } else {
      // computing Coulomb integrals
      shared_ptr<DFType> fullax;
      tie(fullvi, fullax, ignore, ignore) = compute_full_nevpt2(cgeom, ccoeff, acoeff, vcoeff, coeffall, false, false);
      tie(fullai1, fullaa1, fullav1) = slice_ax(fullax);
    }
    if (gaunt_) {
      shared_ptr<DFType> fullax2, fullax3;
      tie(fullvi2, fullax2, fullvi3, fullax3) = compute_full_nevpt2(cgeom, ccoeff, acoeff, vcoeff, coeffall, true, breit_);
      tie(fullai2, fullaa2, fullav2) = slice_ax(fullax2);
      if (breit_)
        tie(fullai3, fullaa3, fullav3) = slice_ax(fullax3);
    }
    fullav = make_shared<NEVMat<DataType>>(fullav1, fullav2, fullav3);
    fullai = make_shared<NEVMat<DataType>>(fullai1, fullai2, fullai3);
    fullaa = make_shared<NEVMat<DataType>>(fullaa1, fullaa2, fullaa3);
  }

  if (optimized_) {
    // Only AA and AV of F'_p are live. Eliminate a complete AO Fock and
    // its half transform: K_A(b,x) = sum_{Q,t} L(Q,t,b) L(Q,t,x).
    const int a=nact_, c=nclosed_, v=nvirt_, ld=c+a+v;
    const size_t qa=size_t(cgeom->naux())*a;
    if (qa>size_t(numeric_limits<int>::max())) throw length_error("NEVPT2 exchange exceeds BLAS range");
    const auto aa=real_ptr(fullaa->data_.at(0)->data());
    const auto av=real_ptr(fullav->data_.at(0)->data());
    fockact_p_=fockact_c_->copy();
    auto fp=fock_c->copy();
    dgemm_("T","N",a,a,int(qa),-.5,aa,int(qa),aa,int(qa),1.,real_ptr(fockact_p_->data()),a);
    dgemm_("T","N",a,v,int(qa),-.5,aa,int(qa),av,int(qa),1.,
           real_ptr(fp->data())+c+size_t(ld)*(c+a),ld);
    fock_p=fp;
  }

  // set 4-index integrals within the active space
  {
    const MatType ints = compute_mat<DataType>(*fullaa, *fullaa);
    auto tmp = ints.clone();
    sort_indices<0,2,1,3,0,1,1,1>(ints.data(), tmp->data(), nact_, nact_, nact_, nact_);
    ints2_ = tmp;
  }

  const double post_df=elapsed();
  if (projected_) {
    compute_projected();
    compute_asrdm();
    compute_hrdm();
    rdm_time+=elapsed()-post_df;
    timer.tick_print("DF and projected densities");
  }
  const double pre_active=elapsed();
  {
    // set qvec
    // TODO check the 2-body energy here
    const btas::CRange<2> range(nact_, nact_*nact_*nact_);
    auto intsv = btas::make_cview(range, ints2_->storage());
    auto rdm2v = btas::make_cview(range, rdm2_->storage());
    auto qvec = make_shared<MatType>(nact_, nact_);
    btas::contract(1.0, intsv, {0,1}, rdm2v, {2,1}, 0.0, *qvec, {0,2}, false, false);
    qvec_ = qvec;
  }
  cout << "    * 3-index integral transformation done" << endl;

  /////////////////////////////////////////////////////////////////////////////////////
  // implemented in nevpt2_mat.cc
  compute_kmat();

  timer.tick_print("K matrices");

  compute_abcd();

  if (verify_ && projected_) {
    // Validate against the original route on the very same CI and integrals.
    // Only explicit verification may materialize the fourth-order densities.
    NEVPT2<DataType> oracle(idata_,geom_,ref_);
    oracle.projected_=oracle.optimized_=false;
    oracle.ints2_=ints2_;
    oracle.fockact_p_=fockact_p_;
    oracle.fockact_c_=fockact_c_;
    oracle.fockact_h_=fockact_h_;
    oracle.fockact_=fockact_;
    oracle.compute_rdm();
    oracle.compute_asrdm();
    oracle.compute_hrdm();
    oracle.compute_abcd();
    check_tensor("rdm3",*rdm3_,*oracle.rdm3_);
    check_tensor("hrdm2",*hrdm2_,*oracle.hrdm2_);
    check_tensor("A3",*amat3_,*oracle.amat3_);
    check_tensor("A3t",*amat3t_,*oracle.amat3t_);
  }
  const double post_active=elapsed();
  timer.tick_print("A, B, C, and D matrices");

  /////////////////////////////////////////////////////////////////////////////////////
  // Contributions in the native BAGEL sector order
  const map<string, int> sect{{"(+0)", 0}, {"(+1)", 1}, {"(-1)", 2}, {"(+2)", 3}, {"(-2)", 4}, {"(+1)'", 5}, {"(-1)'", 6}, {"(+0)'", 7}};
  array<DataType,8> energy;
  fill(energy.begin(), energy.end(), static_cast<DataType>(0.0));

  if (optimized_) {
    gpu::Nevpt2ExternalInput in;
    in.naux=cgeom->naux();
    in.nclosed=nclosed_;
    in.nact=nact_;
    in.nvirt=nvirt_;
    in.norm_thresh=norm_thresh_;
    in.vi=vi.empty() ? real_vi(fullvi) : vi.data();
    in.ozaki=ozaki_;
    in.ozaki_moduli=idata_->get<int>("nevpt2_opt.ozaki_moduli",18);
    in.device=idata_->get<int>("nevpt2_opt.device",idata_->get<int>("_gpu.device",0));
    if (device.owner) {
      in.device_vi=device.vi;
      in.device_ia=nclosed_ ? device.ax : nullptr;
      in.device_va=device.ax+size_t(in.naux)*nact_*(nclosed_+nact_);
    }
    in.va=real_ptr(fullav->data_.at(0)->data());
    in.ia=nclosed_ ? real_ptr(fullai->data_.at(0)->data()) : nullptr;
    in.oeig=oeig.data();
    in.veig=veig.data();
    in.rdm1=real_ptr(rdm1_->data());
    in.rdm2=real_ptr(rdm2_->data());
    in.hrdm1=real_ptr(hrdm1_->data());
    in.hrdm2=real_ptr(hrdm2_->data());
    in.kmat=real_ptr(kmat_->data());
    in.kmat2=real_ptr(kmat2_->data());
    in.kmatp=real_ptr(kmatp_->data());
    in.kmatp2=real_ptr(kmatp2_->data());
    in.tile=idata_->get<int>("nevpt2_opt.tile",0);
    in.max_bytes=size_t(idata_->get<int>("nevpt2_opt.device_mib",0))*1024*1024;
    gpu::Nevpt2ExternalResult result;
    bool used=false;
    if (backend_=="cuda") {
#ifdef BAGEL_CUDA
      used=gpu::nevpt2_external(in,result);
#else
      result.reason="CPU build";
#endif
      if (!used) {
        cout << "NEVPT2_FALLBACK backend=projected reason=" << result.reason << endl;
        backend_="projected";
      } else if (profile_) {
        cout << "NEVPT2_CUDA tile=" << result.tile << " bytes=" << result.bytes
             << " resident=" << result.resident << endl;
        ostringstream route;
        route << setprecision(12) << "NEVPT2_GEMM ozaki=" << result.ozaki_calls
              << " fp64=" << result.fp64_calls << " probes=" << result.ozaki_probes
              << " rejected=" << result.ozaki_rejected << " cached=" << result.ozaki_reuse
              << " fused=" << result.fused_pairs << " abs_fallback=" << result.ozaki_abs_fallback
              << " device=" << in.device << " moduli=" << (result.ozaki_calls ? in.ozaki_moduli : 0)
              << " error=" << result.ozaki_error << " ratio=" << result.ozaki_ratio;
        cout << route.str() << endl;
      }
    }
    if (!used) {
      if (nclosed_ && !in.vi && device.download_vi) {
        vi.resize(size_t(in.naux)*nclosed_*nvirt_);
        device.download_vi(vi.data());
        in.vi=vi.data();
      }
      result.energy=nevpt2_cpu::external(in);
    }
    copy(result.energy.begin(),result.energy.end(),energy.begin());
    external_time=elapsed()-post_active;
    const int a=nact_, p=a*a, h=p*a;
    Matrix a2(h,a,true), a3(h,h,true), s2(h,a,true), s3(h,h,true), sp(p,p,true);
    sort_indices<1,2,0,3,0,1,1,1>(real_ptr(ardm2_->data()),a2.data(),a,a,a,a);
    sort_indices<1,2,0,3,0,1,1,1>(real_ptr(srdm2_->data()),s2.data(),a,a,a,a);
    sort_indices<1,2,0,4,3,5,0,1,1,1>(real_ptr(ardm3_->data()),a3.data(),a,a,a,a,a,a);
    sort_indices<1,2,0,4,3,5,0,1,1,1>(real_ptr(srdm3_->data()),s3.data(),a,a,a,a,a,a);
    sort_indices<0,2,1,3,0,1,1,1>(real_ptr(srdm2_->data()),sp.data(),a,a,a,a);
    auto data=[](const shared_ptr<const MatType>& m){return real_ptr(m->data());};
    const nevpt2_cpu::Primed op{
      data(fullaa->data_.at(0)),data(fock),data(fock_c),data(fock_p),data(fock_h),
      data(srdm2_),sp.data(),data(amat2_),data(dmat2_),
      {s3.data(),s2.data(),data(amat3t_),data(bmat2t_),data(cmat2t_),data(dmat1t_)},
      {a3.data(),a2.data(),data(amat3_),data(bmat2_),data(cmat2_),data(dmat1_)}
    };
    const auto tail=nevpt2_cpu::primed(in,op,x0.empty() ? nullptr : x0.data(),y0.empty() ? nullptr : y0.data());
    copy(tail.begin(),tail.end(),energy.begin()+5);
    for (const auto& x : energy)
      if (!std::isfinite(detail::real(x))) throw runtime_error("nonfinite NEVPT2 sector energy");
  } else {
  // make a list of static distribution
  vector<vector<tuple<int,int,MP2Tag<DataType>,MP2Tag<DataType>>>> tasks(mpi__->size());
  MP2Tag<DataType> dum;
  // distribution of closed-closed
  if (nclosed_) {
    StaticDist ijdist(nclosed_*(nclosed_+1)/2, mpi__->size());
    for (int inode = 0; inode != mpi__->size(); ++inode) {
      for (int i = 0, cnt = 0; i < nclosed_; ++i)
        for (int j = i; j < nclosed_; ++j, ++cnt)
          if (cnt >= ijdist.start(inode) && cnt < ijdist.start(inode) + ijdist.size(inode))
            tasks[inode].push_back(make_tuple(j, i, /*mpitags*/dum,dum));
    }
  }
  // distribution of virt-virt (cheap as both involve active indices)
  {
    StaticDist ijdist(nvirt_*(nvirt_+1)/2, mpi__->size());
    for (int inode = 0; inode != mpi__->size(); ++inode) {
      for (int i = 0, cnt = 0; i < nvirt_; ++i)
        for (int j = i; j < nvirt_; ++j, ++cnt)
          if (cnt >= ijdist.start(inode) && cnt < ijdist.start(inode) + ijdist.size(inode))
            tasks[inode].push_back(make_tuple(j+nclosed_+nact_, i+nclosed_+nact_, /*mpitags*/dum,dum));
    }
  }
  // distribution of closed (sort of cheap)
  if (nclosed_) {
    StaticDist ijdist(nclosed_, mpi__->size());
    for (int inode = 0; inode != mpi__->size(); ++inode) {
      for (int i = 0; i < nclosed_; ++i)
        if (i >= ijdist.start(inode) && i < ijdist.start(inode) + ijdist.size(inode))
          tasks[inode].push_back(make_tuple(i, -1, /*mpitags*/dum,dum));
    }
  }
  // distribution of virt for S_r(-1) (sort of cheap)
  {
    StaticDist ijdist(nvirt_, mpi__->size());
    for (int inode = 0; inode != mpi__->size(); ++inode) {
      for (int i = 0; i < nvirt_; ++i)
        if (i >= ijdist.start(inode) && i < ijdist.start(inode) + ijdist.size(inode))
          tasks[inode].push_back(make_tuple(i+nclosed_+nact_, -1, /*mpitags*/dum,dum));
    }
  }
  {
    int nmax = 0;
    for (auto& i : tasks)
      if (nmax < i.size()) nmax = i.size();
    for (auto& i : tasks) {
      const int n = i.size();
      for (int j = 0; j != nmax-n; ++j) i.push_back(make_tuple(-1,-1,dum,dum));
    }
  }

  map<int,shared_ptr<MP2Cache_<DataType>>> cache, cache2, cache3;
  tie(cache, cache2, cache3) = set_up_cache(cgeom, fullvi, fullvi2, fullvi3, tasks);

  const int nloop = tasks.front().size();
  const int ncache = max(3, min(static_cast<int>(memory_size/(nvirt_*nvirt_)), 20));
  cout << "    * ncache = " << ncache << endl;
  for (int n = 0; n != min(ncache, nloop); ++n) {
    for (auto& i : cache)
      i.second->block(n, -1);
    for (auto& i : cache2)
      i.second->block(n, -1);
    for (auto& i : cache3)
      i.second->block(n, -1);
  }

  auto get_cached_block = [this,&cache,&cache2,&cache3](const int n) {
    map<int,shared_ptr<const MatType>> a, b, c;
    for (auto& i : cache)
      a.emplace(i.first, (*i.second)(n));
    for (auto& i : cache2)
      b.emplace(i.first, (*i.second)(n));
    for (auto& i : cache3)
      c.emplace(i.first, (*i.second)(n));
    return make_shared<NEVMat<DataType>>(a, b, c);
  };

  for (int n = 0; n != nloop; ++n) {
    // take care of data. The communication should be hidden
    if (n+ncache < nloop) {
      for (auto& i : cache)
        i.second->block(n+ncache, n-1);
      for (auto& i : cache2)
        i.second->block(n+ncache, n-1);
      for (auto& i : cache3)
        i.second->block(n+ncache, n-1);
    }

    const int i = get<0>(cache.begin()->second->task(n));
    const int j = get<1>(cache.begin()->second->task(n));

#ifndef NDEBUG
    if (gaunt_) {
      assert(i == get<0>(cache2.begin()->second->task(n)) && j == get<1>(cache2.begin()->second->task(n)));
      if (breit_)
        assert(i == get<0>(cache3.begin()->second->task(n)) && j == get<1>(cache3.begin()->second->task(n)));
    }
#endif

    // wait till the data is available
    for (auto& i : cache)
      i.second->data_wait(n);
    for (auto& i : cache2)
      i.second->data_wait(n);
    for (auto& i : cache3)
      i.second->data_wait(n);

    if (i < 0 && j < 0) {
      continue;
    } else if (i < nclosed_ && j < nclosed_ && i >= 0 && j >= 0) {
      shared_ptr<const NEVMat<DataType>> iblock = get_cached_block(i);
      shared_ptr<const NEVMat<DataType>> jblock = get_cached_block(j);

      // S(0)ij,rs sector
      {
        const MatType mat = compute_mat<DataType>(*iblock, *jblock);
        DataType en = 0.0;
        for (int v = 0; v != nvirt_; ++v) {
          for (int u = v+1; u < nvirt_; ++u) {
            const DataType vu = mat(v, u);
            const DataType uv = mat(u, v);
            en += (fac2*(detail::conj(uv)*uv + detail::conj(vu)*vu) - 2.0*detail::real(detail::conj(uv)*vu)) / (-veig(v)+oeig(i)-veig(u)+oeig(j));
          }
          if (is_same<DataType,double>::value) {
            const DataType vv = mat(v, v);
            en += detail::conj(vv)*vv / (-veig(v)+oeig(i)-veig(v)+oeig(j));
          }
        }
        if (i != j) en *= 2.0;
        energy[sect.at("(+0)")] += en * (fac2*0.5); // 0.5 when relativistic
      }

      // active part
      const NEVView<DataType> iablock = fullai->slice(i*nact_, (i+1)*nact_);
      const NEVView<DataType> jablock = fullai->slice(j*nact_, (j+1)*nact_);
      // S(1)ij,r sector
      {
        // utility function
        auto multiply_nt = [](const ViewType a, const ViewType b) {
          MatType out(a.ndim(), b.ndim(), true);
          btas::contract(1.0, a, {0,1}, b, {2,1}, 0.0, out, {0,2}, false, false);
          return out;
        };
        const MatType mat_va = compute_mat<DataType>(*iblock, jablock);
        const MatType mat_av = compute_mat<DataType>(iablock, *jblock);
        // hole density matrix
        const MatType mat_vaR = multiply_nt(mat_va, *hrdm1_);
        const MatType mat_avR(*hrdm1_ * mat_av);
        // K' matrix
        const MatType mat_vaKp = multiply_nt(mat_va, *kmatp_);
        const MatType mat_avKp(*kmatp_ * mat_av);

        DataType en1 = 0.0;
        for (int v = 0; v != nvirt_; ++v) {
          DataType norm = 0.0;
          DataType denom = 0.0;
          for (int a = 0; a != nact_; ++a) {
            const DataType va = detail::conj(mat_va(v, a));
            const DataType av = detail::conj(mat_av(a, v));
            const DataType vaR = mat_vaR(v, a);
            const DataType avR = mat_avR(a, v);
            const DataType vaK = mat_vaKp(v, a);
            const DataType avK = mat_avKp(a, v);
            norm  += (fac2*(va*vaR + av*avR) - av*vaR - va*avR);
            denom += (fac2*(va*vaK + av*avK) - av*vaK - va*avK);
          }
          if (abs(norm) > norm_thresh_)
            en1 += norm / (-denom/norm-veig(v)+oeig(i)+oeig(j));
        }
        if (i == j) en1 *= 0.5;
        energy[sect.at("(+1)")] += en1;
      }

      // S(2)ij,rs sector
      const MatType mat_aa = compute_mat<DataType>(iablock, jablock);
      MatType mat_aaR(nact_, nact_, true);
      MatType mat_aaK(nact_, nact_, true);
      auto vmat_aaR = btas::group(mat_aaR,0,2);
      auto vmat_aaK = btas::group(mat_aaK,0,2);
      btas::contract(1.0, *hrdm2_,  {0,1}, btas::group(mat_aa,0,2), {1}, 0.0, vmat_aaR, {0});
      btas::contract(1.0, *kmatp2_, {0,1}, btas::group(mat_aa,0,2), {1}, 0.0, vmat_aaK, {0});
      const DataType norm2  = (i == j ? 0.5 : 1.0) * blas::dot_product(mat_aa.data(), mat_aa.size(), mat_aaR.data());
      const DataType denom2 = (i == j ? 0.5 : 1.0) * blas::dot_product(mat_aa.data(), mat_aa.size(), mat_aaK.data());
      if (abs(norm2) > norm_thresh_)
        energy[sect.at("(+2)")] += norm2 / (-denom2/norm2 + oeig(i)+oeig(j));


    } else if (i >= nclosed_+nact_ && j >= nclosed_+nact_) {
      // S(-2)rs sector
      const int iv = i-nclosed_-nact_;
      const int jv = j-nclosed_-nact_;
      const NEVView<DataType> iablock = fullav->slice(iv*nact_, (iv+1)*nact_);
      const NEVView<DataType> jablock = fullav->slice(jv*nact_, (jv+1)*nact_);
      MatType mat_aa = compute_mat<DataType>(iablock, jablock);
      MatType mat_aaR(nact_, nact_, true);
      MatType mat_aaK(nact_, nact_, true);
      auto vmat_aaR = btas::group(mat_aaR,0,2);
      auto vmat_aaK = btas::group(mat_aaK,0,2);
      btas::contract(1.0, *rdm2_,  {1,0}, btas::group(mat_aa,0,2), {1}, 0.0, vmat_aaR, {0});
      btas::contract(1.0, *kmat2_, {1,0}, btas::group(mat_aa,0,2), {1}, 0.0, vmat_aaK, {0});
      const DataType norm  = (iv == jv ? 0.5 : 1.0) * blas::dot_product(mat_aa.data(), mat_aa.size(), mat_aaR.data());
      const DataType denom = (iv == jv ? 0.5 : 1.0) * blas::dot_product(mat_aa.data(), mat_aa.size(), mat_aaK.data());
      if (abs(norm) > norm_thresh_)
        energy[sect.at("(-2)")] += norm / (denom/norm - veig[iv] - veig[jv]);

    } else if (i >= nclosed_+nact_ && j < 0) {
      // S(-1)r sector
      shared_ptr<MatType> ardm3_sorted = ardm3_->clone();
      shared_ptr<MatType> ardm2_sorted = make_shared<MatType>(nact_*nact_*nact_, nact_, true);
      sort_indices<1,2,0,3,    0,1,1,1>(ardm2_->data(), ardm2_sorted->data(), nact_, nact_, nact_, nact_);
      sort_indices<1,2,0,4,3,5,0,1,1,1>(ardm3_->data(), ardm3_sorted->data(), nact_, nact_, nact_, nact_, nact_, nact_);
      const int iv = i-nclosed_-nact_;
      const NEVView<DataType> rblock = fullav->slice(iv*nact_, (iv+1)*nact_);
      const MatType bac = compute_mat<DataType>(rblock, *fullaa, true);
      VecType abc(nact_*nact_*nact_);
      sort_indices<1,0,2,0,1,1,1>(bac.data(), abc.data(), nact_, nact_, nact_);
      VecType heff(nact_);
      for (int a = 0; a != nact_; ++a)
        heff(a) = detail::conj(2.0*fock_p->element(a+nclosed_, i) - fock_c->element(a+nclosed_, i));
      const DataType norm = abc % (*ardm3_sorted % abc) + detail::real(heff % (2.0 * *ardm2_sorted % abc + *rdm1_ * heff));
      const DataType denom = abc % (*amat3_ % abc) + detail::real(heff % (*bmat2_ % abc + *cmat2_ * abc + *dmat1_ * heff));
      if (abs(norm) > norm_thresh_)
        energy[sect.at("(-1)'")] += norm / (-denom/norm - veig[iv]);

    } else if (i < nclosed_ && j < 0) {
      // (g|vi) with i fixed
      shared_ptr<const NEVMat<DataType>> iblock = get_cached_block(i);

      // (g|ai) with i fixed
      const NEVView<DataType> iablock = fullai->slice(i*nact_, (i+1)*nact_);
      // reordered srdm
      MatType srdm2_p(nact_*nact_, nact_*nact_);
      sort_indices<0,2,1,3,0,1,1,1>(srdm2_->data(), srdm2_p.data(), nact_, nact_, nact_, nact_);

      for (int r = 0; r != nvirt_; ++r) {
        const NEVView<DataType> ibr = iblock->slice(r, r+1);
        const NEVView<DataType> rblock = fullav->slice(r*nact_, (r+1)*nact_);

        // S(-1)i,rs sector
        for (int s = r; s != nvirt_; ++s) {
          const NEVView<DataType> ibs = iblock->slice(s, s+1);
          const NEVView<DataType> sblock = fullav->slice(s*nact_, (s+1)*nact_);
          const MatType mat1 = compute_mat<DataType>(ibs, rblock); // (is|ar) (irs fixed)
          const MatType mat2 = compute_mat<DataType>(ibr, sblock); // (ir|as) (irs fixed)
          const MatType mat1R(mat1 * *rdm1_);
          const MatType mat2R(mat2 * *rdm1_);
          const MatType mat1K(mat1 * *kmat_);
          const MatType mat2K(mat2 * *kmat_);
          const DataType norm  = (r == s ? 1.0 : 2.0) * ((fac2*0.5)*(mat2R.dot_product(mat2) + mat1R.dot_product(mat1)) - detail::real(mat2R.dot_product(mat1)));
          const DataType denom = (r == s ? 1.0 : 2.0) * ((fac2*0.5)*(mat2K.dot_product(mat2) + mat1K.dot_product(mat1)) - detail::real(mat2K.dot_product(mat1)));
          if (abs(norm) > norm_thresh_)
            energy[sect.at("(-1)")] += norm / (denom/norm + oeig(i) - veig[r] - veig[s]);
        }

        // S(0)ir sector
        const MatType mat1 = compute_mat<DataType>(ibr, *fullaa); // (ir|ab)  as (1,nact_*nact_)
        const MatType mat2 = compute_mat<DataType>(rblock, iablock); // (ra|bi) as (nact_, nact_)
        const MatType mat1S(mat1 * *srdm2_);
        const MatType mat1A(mat1 * *amat2_);
        const MatType mat1Ssym(mat1S + (mat1 ^ *srdm2_));
        const MatType mat1Asym(mat1A + (mat1 ^ *amat2_));
              MatType mat2Sp(nact_, nact_, true);
              MatType mat2D (nact_, nact_, true);
        auto vmat2Sp = group(mat2Sp,0,2);
        auto vmat2D  = group(mat2D ,0,2);
        btas::contract(1.0, srdm2_p, {1,0}, btas::group(mat2,0,2), {1}, 0.0, vmat2Sp, {0});
        btas::contract(1.0, *dmat2_, {1,0}, btas::group(mat2,0,2), {1}, 0.0, vmat2D , {0});
        const int ir = r + nclosed_ + nact_;
        const DataType norm = detail::real(-fac2*mat1S.dot_product(mat1) + blas::dot_product(mat1Ssym.data(), mat1Ssym.size(), mat2.data()) + mat2Sp.dot_product(mat2))
                            + detail::real( fac2*detail::conj(fock->element(ir,i) - fock_c->element(ir,i))*(fock_c->element(ir,i) + fock_h->element(ir,i)))
                            + fac2*detail::conj(fock_c->element(ir,i))*fock_c->element(ir,i);
        const DataType denom = fac2*mat1A.dot_product(mat1) - blas::dot_product(mat1Asym.data(), mat1Asym.size(), mat2.data()) + mat2D.dot_product(mat2);
        if (abs(norm) > norm_thresh_)
          energy[sect.at("(+0)'")] += norm / (-denom/norm + oeig(i) - veig[r]);
      }

      // S(1)i sector
      shared_ptr<MatType> ardm3_sorted = srdm3_->clone();
      shared_ptr<MatType> ardm2_sorted = make_shared<MatType>(nact_*nact_*nact_, nact_, true);
      sort_indices<1,2,0,3,    0,1,1,1>(srdm2_->data(), ardm2_sorted->data(), nact_, nact_, nact_, nact_);
      sort_indices<1,2,0,4,3,5,0,1,1,1>(srdm3_->data(), ardm3_sorted->data(), nact_, nact_, nact_, nact_, nact_, nact_);
      const MatType bac = compute_mat<DataType>(iablock, *fullaa, true);
      VecType abc(nact_*nact_*nact_);
      sort_indices<1,0,2,0,1,1,1>(bac.data(), abc.data(), nact_, nact_, nact_);
      VecType heff(nact_);
      for (int a = 0; a != nact_; ++a)
        heff(a) = fock_c->element(a+nclosed_, i);
      const DataType norm  = abc % (*ardm3_sorted % abc) + detail::real(heff % (2.0 * *ardm2_sorted % abc + *hrdm1_->get_conjg() * heff));
      const DataType denom = abc % (*amat3t_ % abc)      + detail::real(heff % (*bmat2t_ % abc + *cmat2t_ * abc + *dmat1t_ * heff));
      energy[sect.at("(+1)'")] += norm / (-denom/norm + oeig(i));
    }
  }

  // just to double check that all the communition is done
  for (auto& i : cache)
    i.second->wait();
  for (auto& i : cache2)
    i.second->wait();
  for (auto& i : cache3)
    i.second->wait();
  }
  // allreduce energy contributions
  mpi__->allreduce(energy.data(), energy.size());
  energy_ = detail::real(accumulate(energy.begin(), energy.end(), static_cast<DataType>(0.0)));

  if (profile_ && is_same<DataType,double>::value) {
    const double total=elapsed();
    ostringstream msg;
    msg << setprecision(17) << "NEVPT2_RESULT backend=" << backend_ << " state=" << istate_
        << " nclosed=" << nclosed_ << " nact=" << nact_ << " nvirt=" << nvirt_ << " naux=" << cgeom->naux()
        << " ref=" << ref_->energy(istate_) << " corr=" << energy_ << " total=" << energy_+ref_->energy(istate_)
        << " sectors=";
    for (int i=0;i<8;++i) msg << (i ? "," : "") << detail::real(energy[i]);
    msg << " seconds=" << total << " rdm=" << rdm_time << " fock=" << post_fock-pre_fock
        << " df=" << post_df-post_fock << " active=" << post_active-pre_active
        << " external=" << (optimized_ ? external_time : total-post_active)
        << " primed=" << (optimized_ ? total-post_active-external_time : 0.);
    cout << msg.str() << endl;
  }
  cout << "    * assembly done" << endl << endl;

  const string stateid = ref_->nstate() > 1 ? (" state " + to_string(istate_)) : "";
  cout << "      NEVPT2" << stateid << " correlation energy: " << fixed << setw(15) << setprecision(10) << energy_ << setw(10) << setprecision(2) << timer.tick() << endl << endl;
  for (auto& i : sect)
    cout << "          " << setw(7) << left << i.first << right << setw(15) << setprecision(10) << energy[i.second] << endl;
  cout << endl;

  energy_ += ref_->energy(istate_);
  cout << "      NEVPT2" << stateid << " total energy:       " << fixed << setw(15) << setprecision(10) << energy_ << endl << endl;

}

#define NEVPT2IMPL
#include <src/pt2/nevpt2/nevpt2_rdm.cpp>
#include <src/pt2/nevpt2/nevpt2_mat.cpp>
#undef NEVPT2IMPL

template class bagel::NEVPT2<double>;
template class bagel::NEVPT2<complex<double>>;
