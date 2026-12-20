//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: mofile.cc
// Copyright (C) 2011 Quantum Simulation Technologies, Inc.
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

#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <future>
#include <sstream>
#include <src/casopt/context.h>
#include <src/multi/casscf/cuda/ci/ci.h>
#include <src/casopt/df_store.h>
#include <src/ci/fci/mofile.h>
#include <src/scf/hf/fock.h>
#include <src/util/f77.h>
#include <src/util/prim_op.h>

using namespace std;
using namespace bagel;


MOFile::MOFile(const shared_ptr<const Reference> ref, const string method)
: geom_(ref->geom()), ref_(ref), coeff_(ref_->coeff()) {

  const bool do_df = geom_->df().get();
  if (!do_df) throw runtime_error("MOFile is implemented only with density fitting");

  hz_ = method == "HZ";
}


MOFile::MOFile(const shared_ptr<const Reference> ref, const shared_ptr<const Matrix> c, const string method)
: hz_(false), geom_(ref->geom()), ref_(ref), coeff_(c) {

  const bool do_df = geom_->df().get();
  if (!do_df) throw runtime_error("MOFile is implemented only with density fitting");

  hz_ = method == "HZ";
}


void MOFile::init(const int nstart, const int nfence, const bool store) {

  // first compute all the AO integrals in core
  nocc_ = nfence - nstart;

  // The active AO half transform is independent of the closed-shell Fock.
  // Keep MPI, CUDA and the scoped CASSCF context on the calling thread.
  mo2e_1ext_.reset();
  future<double> active_half;
  bool raw_candidate=false;
  future<void> first_touch;
  const auto* packed = casopt::active_packed_df();
  if (packed && packed->ready && packed->device && nstart > 0 && nocc_ > 0 &&
      casopt::active_config().hessian == "df_projected" && mpi__->size() == 1 &&
      packed->owner_df == geom_->df().get() && geom_->df()->block().size() <= 1) {
    const auto df = geom_->df();
    const auto src = df->block().empty() ? nullptr : df->block(0);
    const int n = packed->n, q = packed->q, a = nocc_;
    if ((!src || (src->astart() == 0 && src->b1start() == 0 && src->b2start() == 0 &&
        src->asize() == size_t(q) && src->b1size() == size_t(n) && src->b2size() == size_t(n))) &&
        coeff_->ndim() == n && coeff_->mdim() >= nfence) {
      const auto dist = src ? src->adist_now() : make_shared<const StaticDist>(q, 1);
      auto dst = make_shared<DFBlock>(dist, dist, q, a, n, 0, 0, 0, src && src->averaged());
      mo2e_1ext_ = make_shared<DFHalfDist>(df, a);
      mo2e_1ext_->add_block(dst);
      raw_candidate=true;
      const bool on_device=packed->device->begin_raw(src ? src->data() : nullptr,a,thread_budget::available_extra_worker_bytes(0,0)/4);
      if (!src && !on_device) throw logic_error("Missing device DF half transform");
      const auto coeff = coeff_;
      const int threads = thread_budget::worker_threads();
      // The async future joins on unwinding. Own all three arrays until then.
      if (on_device) {
        // Fault in the pageable DFBlock before the download, while the
        // device builds the core Fock. No host contraction is needed.
        const auto& cfg = casopt::active_config();
        const bool defer = store && cfg.active_cache && cfg.denominator == "exact_batched" &&
            cfg.optimizer_model != "so_sci_lbfgs" && packed->device->deferred_raw();
        if (!defer) first_touch=async(launch::async,[dst,q,a,n] {
          for (size_t i=0;i<size_t(q)*a*n;i+=4096/sizeof(double)) dst->data()[i]=0.;
        });
      } else {
        active_half = async(threads > 1 ? launch::async : launch::deferred,
                            [src,dst,coeff,nstart,n,q,a,threads] {
          thread_budget::ScopedWorkerBudget budget(max(1, threads-1));
          const double start = casopt::now_sec();
          casopt::raw_half_transform_direct(src->data(), q, n, coeff->element_ptr(0,nstart), n, a, dst->data());
          return casopt::now_sec() - start;
        });
      }
    }
  }

  // core energy is set here
  if (nstart != 0) {
    shared_ptr<const Matrix> hcore = ref_->hcore() ? ref_->hcore() : make_shared<Hcore>(geom_);
    core_fock_ = make_shared<Fock<1>>(geom_, hcore, nullptr, coeff_->slice(0,nstart), /*grad*/store, /*rhf*/true);
    if (!raw_candidate || !packed->device->core_energy(nstart, coeff_->data(), hcore->data(),
                                                       core_fock_->data(), core_energy_)) {
      shared_ptr<const Matrix> den = coeff_->form_density_rhf(nstart);
      core_energy_ = (*den * (*hcore+*core_fock_)).trace() * 0.5;
    }
  } else {
    core_fock_ = ref_->hcore();
    core_energy_ = 0.0;
  }

  // one electron part
  shared_ptr<const Matrix> buf1e = compute_mo1e(nstart, nfence);

  // two electron part.
  // this fills mo2e_1ext_ and returns buf2e which is an ii/ii quantity
  if (active_half.valid()) {
    const double start = casopt::now_sec();
    const double work = active_half.get();
    if (casopt::active_config().profile) {
      const double wait = casopt::now_sec()-start;
      ostringstream timings;
      timings << fixed << setprecision(6) << "  CAS_FCI_HALF raw_s=" << work << " wait_s=" << wait;
      cout << timings.str() << endl;
    }
  }
  if (first_touch.valid()) first_touch.get();
  if (raw_candidate)
    packed->device->finish_raw(coeff_->element_ptr(0,nstart),mo2e_1ext_->block(0)->data());
  shared_ptr<const Matrix> buf2e = compute_mo2e(nstart, nfence);

  compress_and_set(buf1e, buf2e);
}


void MOFile::compress_and_set(shared_ptr<const Matrix> buf1e, shared_ptr<const Matrix> buf2e) {

  // mo2e is compressed in KH case, not in HZ case
  const int nocc = nocc_;
  sizeij_ = hz_ ? nocc*nocc : nocc*(nocc+1)/2;
  mo2e_ = make_shared<Matrix>(sizeij_, sizeij_, true);

  if (auto* ci=gpu::active_ci(); ci && !hz_ && ci->active_size()==nocc) {
    mo1e_=make_shared<CSymMatrix>(nocc,true);
    ci->pack_mo(buf1e->data(),buf2e->data(),mo1e_->data(),mo2e_->data());
    return;
  }
  if (!hz_) {
    int ij = 0;
    for (int i = 0; i != nocc; ++i) {
      for (int j = 0; j <= i; ++j, ++ij) {
        int kl = 0;
        for (int k = 0; k != nocc; ++k)
          for (int l = 0; l <= k; ++l, ++kl)
            mo2e(kl, ij) = buf2e->element(l+k*nocc, j+i*nocc);
      }
    }
  } else {
    // In this case, there is no compression (this is actually necessary)
    // Is currently ordered like (ij|kl), should be ordered like (ik|jl), with the last index moving the fastest
    // Equivalent to             <ik|jl> --> <ij|kl>
    sort_indices<0,2,1,3,0,1,1,1>(buf2e->data(), mo2e_->data(), nocc_, nocc_, nocc_, nocc_);
  }

  // h'kl = hkl - 0.5 sum_j (kj|jl)
  mo1e_ = make_shared<CSymMatrix>(nocc, true);
  int ij = 0;
  for (int i = 0; i != nocc; ++i) {
    for (int j = 0; j <= i; ++j, ++ij) {
      mo1e(ij) = buf1e->element(j,i);
      if (!hz_) {
        for (int k = 0; k != nocc; ++k)
          mo1e(ij) -= 0.5*buf2e->element(k+i*nocc, k+j*nocc);
      }
    }
  }
}


void MOFile::update_1ext_ints(const shared_ptr<const Matrix>& coeff) {
  assert(mo2e_1ext_->nocc() == nocc_);
  assert(coeff->ndim() == nocc_);
  // A square active rotation is independent for each external AO.
  // Reuse the raw half when neither it nor its block has another reader.
  const auto* packed = casopt::active_packed_df();
  if (packed && packed->device && packed->owner_df == geom_->df().get() &&
      coeff->mdim() == nocc_ && coeff->ndim() == nocc_ && nocc_ > 0 &&
      mo2e_1ext_.use_count() == 1 && mo2e_1ext_->block().size() == 1 &&
      mo2e_1ext_->block().front().use_count() == 1) {
    auto& block = *mo2e_1ext_->block().front();
    const int q=packed->q, n=packed->n, a=nocc_;
    if (block.asize()==size_t(q) && block.b1size()==size_t(a) && block.b2size()==size_t(n)) {
      if (packed->device->rotate_raw(block.data(),coeff->data())) return;
      packed->device->materialize_raw(block.data());
      const int nt=min(n,thread_budget::worker_threads());
      const size_t stride=size_t(q)*a;
      vector<double> scratch(stride*nt);
#ifdef _OPENMP
      #pragma omp parallel num_threads(nt) if (nt>1 && !omp_in_parallel())
#endif
      {
        casopt::LocalMKLSerialGuard guard(nt>1);
        double* tmp=scratch.data();
#ifdef _OPENMP
        tmp+=stride*omp_get_thread_num();
        #pragma omp for schedule(static)
#endif
        for (int j=0;j<n;++j) {
          double* slice=block.data()+stride*j;
          dgemm_("N","N",q,a,a,1.,slice,q,coeff->data(),a,0.,tmp,q);
          copy_n(tmp,stride,slice);
        }
      }
      return;
    }
  }
  if (packed && packed->device && packed->owner_df == geom_->df().get() && mo2e_1ext_->block().size()==1)
    packed->device->materialize_raw(mo2e_1ext_->block(0)->data());
  mo2e_1ext_ = mo2e_1ext_->transform_occ(coeff);
}


shared_ptr<const Matrix> Jop::compute_mo1e(const int nstart, const int nfence) {
  if (auto* ci=gpu::active_ci(); ci && ci->active_size()==nfence-nstart) {
    auto projected=make_shared<Matrix>(nocc_,nocc_);
    ci->core_mo(coeff_->ndim(),coeff_->element_ptr(0,nstart),core_fock_->data(),projected->data());
    return projected;
  }
  const MatView ocoeff = coeff_->slice(nstart, nfence);
  return make_shared<const Matrix>(ocoeff % *core_fock_ * ocoeff);
}


shared_ptr<const Matrix> Jop::compute_mo2e(const int nstart, const int nfence) {

  assert(nfence-nstart > 0);
  const MatView cdata = coeff_->slice(nstart, nfence);

  // Both paths supply unwhitened B*A, including for later orbital rotations.
  shared_ptr<DFHalfDist> half = mo2e_1ext_ ? mo2e_1ext_ : geom_->df()->compute_half_transform(cdata);

  // second index transformation and (D|ii) = J^-1/2_DE (E|ii)
  // TODO : DFDistT needs to be modified to handle cases where number of nodes is larger than half->nocc() * cdata.mdim()
  shared_ptr<DFFullDist> buf;
  if (half->nocc() * cdata.mdim() > mpi__->size()) {
    const auto* packed = casopt::active_packed_df();
    if (packed && packed->device && packed->owner_df == geom_->df().get() &&
        nocc_<=16 && mo2e_1ext_ && half->block().size()==1 && cdata.ndim()==packed->n && nocc_==cdata.mdim()) {
      const auto raw = half->block(0)->data();
      const auto metric = geom_->df()->data2()->data();
      // DFDistT::apply_J uses M^T, the serial DFBlock route uses M.
      const bool transpose = !geom_->df()->serial();
      auto eri = make_shared<Matrix>(nocc_*nocc_, nocc_*nocc_);
      if (packed->device->active_eri(raw, cdata.data(), metric, transpose, eri->data(), nullptr)) return eri;
      packed->device->materialize_raw(raw);
      auto pairs = half->compute_second_transform(cdata);
      buf = pairs->apply_J();
      auto result = buf->form_4index(buf, 1.0);
      packed->device->active_eri(raw, cdata.data(), metric, transpose, result->data(), pairs->block(0)->data());
      return result;
    } else {
      buf = half->compute_second_transform(cdata)->apply_J();
    }
  } else {
    buf = half->apply_J()->compute_second_transform(cdata);
  }

  // we want to store half-transformed quantity for latter convenience
  mo2e_1ext_ = half;

  // assembles (ii|ii) = (ii|D)(D|ii)
  return buf->form_4index(buf, 1.0);

}


