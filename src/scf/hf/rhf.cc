//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: rhf.cc
// Copyright (C) 2013 Quantum Simulation Technologies, Inc.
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

#include <src/scf/atomicdensities.h>
#include <src/scf/hf/rhf.h>
#include <src/scf/hf/rhf_backend.h>
#include <src/scf/hf/compensated_df.h>
#include <sstream>
#include <src/scf/hf/fock.h>
#include <src/prop/multipole.h>
#include <src/prop/sphmultipole.h>
#include <src/scf/dhf/population_analysis.h>
#include <src/util/muffle.h>

using namespace bagel;
using namespace std;

BOOST_CLASS_EXPORT_IMPLEMENT(RHF)

RHF::RHF(const shared_ptr<const PTree> idata, const shared_ptr<const Geometry> geom, const shared_ptr<const Reference> re)
 : RHF(idata, geom, re, CoreMatrices{}) { }

RHF::RHF(shared_ptr<const PTree> idata, shared_ptr<const Geometry> geom, shared_ptr<const Reference> re, CoreMatrices core)
 : SCF_base(idata, geom, re, !idata->get<bool>("df",true), core), dodf_(idata->get<bool>("df",true)), restarted_(false) {

  cout << indent << "*** RHF ***" << endl << endl;
  if (nocc_ != noccB_) throw runtime_error("Closed shell SCF was called with nact != 0");

  // TODO In the future, this should probably be moved to SCF_base and designed to work properly there
  lshift_ = idata->get<double>("levelshift", 0.0);
  if (lshift_ != 0.0) {
    cout << "  level shift : " << setprecision(3) << lshift_ << endl << endl;
    levelshift_ = make_shared<ShiftVirtual<DistMatrix>>(nocc_, lshift_);
  }
}


void RHF::compute() { compute(nullptr); }

void RHF::compute(shared_ptr<const Matrix>* final_fock) {
  if (idata_->get<bool>("compensated_df", false)) {
    auto df = geom_->df();
    if (!dodf_ || dofmm_ || do_grad_ || restarted_ || restart_ || mpi__->size() != 1 ||
        !df || !df->naux() || !df->data2() || df->block().size() != 1 || df->block(0)->asize() != df->naux())
      throw runtime_error("compensated_df requires single-rank CPU DF-RHF energy without restart");
    CompensatedDF reference(df);
    cout << indent << "CPU RHF compensated DF reference" << endl;
    compute_impl(&reference, final_fock);
    return;
  }
  compute_impl(nullptr, final_fock);
}

void RHF::compute_impl(RHFBackend* backend, shared_ptr<const Matrix>* final_fock) {
  if (final_fock) final_fock->reset();
  Timer scftime;

  shared_ptr<const Matrix> previous_fock = hcore_;

  shared_ptr<const Matrix> aodensity_;

  shared_ptr<const DistMatrix> tildex = tildex_->distmatrix();
  shared_ptr<const DistMatrix> hcore = hcore_->distmatrix();
  shared_ptr<const DistMatrix> overlap = overlap_->distmatrix();
  shared_ptr<const DistMatrix> coeff;
  shared_ptr<const DistMatrix> aodensity;

  auto diagonalize = [&](DistMatrix& a) {
    if (backend) backend->diagonalize(a, eig());
    else a.diagonalize(eig());
  };

  // The initial orbital guess and the iterations use the same occupied
  // projector. Only an iteration needs the optional fused DIIS residual.
  shared_ptr<const Matrix> residual;
  auto occupied_fock = [&](bool iteration) -> shared_ptr<const Matrix> {
    auto occupied = coeff_->slice(0, nocc_);
    if (!backend) return make_shared<Fock<1>>(geom_, hcore_, nullptr, occupied, do_grad_, true);
    auto density = iteration ? aodensity_ : coeff_->form_density_rhf(nocc_);
    residual.reset();
    return backend->fock(*hcore_, *density, &occupied, iteration ? overlap_.get() : nullptr, residual);
  };

  if (!restarted_) {
    if (coeff_ == nullptr) {
      shared_ptr<const DistMatrix> fock = previous_fock->distmatrix();
      if (geom_->spherical()) {
        auto aden = make_shared<const AtomicDensities>(geom_);
        shared_ptr<const Matrix> focka;
        if (!dofmm_) {
          if (dodf_) {
            if (backend) focka = backend->fock(*hcore_, *aden, nullptr, nullptr, residual);
            else focka = make_shared<const Fock<1>>(geom_, hcore_, aden, schwarz_);
          } else {
            focka = make_shared<const Fock<0>>(geom_, hcore_, aden, schwarz_);
          }
        } else {
          focka = compute_Fock_FMM(aden);
        }
        fock = focka->distmatrix();
      }
      DistMatrix intermediate = *tildex % *fock * *tildex;
      diagonalize(intermediate);
      coeff = make_shared<const DistMatrix>(*tildex * intermediate);
    } else {
      shared_ptr<const Matrix> focka;
      if (!dofmm_) {
        if (!dodf_) {
          aodensity_ = coeff_->form_density_rhf(nocc_);
          focka = make_shared<const Fock<0>>(geom_, hcore_, aodensity_, schwarz_);
        } else {
          focka = occupied_fock(false);
        }
      } else {
        aodensity_ = coeff_->form_density_rhf(nocc_);
        focka = compute_Fock_FMM(aodensity_, make_shared<const Matrix>(coeff_->slice(0, nocc_)));
      }
      DistMatrix intermediate = *tildex % *focka->distmatrix() * *tildex;
      diagonalize(intermediate);
      coeff = make_shared<const DistMatrix>(*tildex * intermediate);
    }
    coeff_ = make_shared<const Coeff>(*coeff->matrix());

    cout << indent << "=== Nuclear Repulsion ===" << endl << indent << endl;
    cout << indent << fixed << setprecision(10) << setw(15) << geom_->nuclear_repulsion() << endl << endl;
    cout << indent << "    * DIIS with orbital gradients will be used." << endl << endl;
    scftime.tick_print("SCF startup");
    cout << endl;
    cout << indent << "=== RHF iteration (" + geom_->basisfile() + ") ===" << endl << indent << endl;

    diis_ = make_shared<DIIS<DistMatrix>>(diis_size_);
  } else {
    coeff = coeff_->distmatrix();
  }

  aodensity_ = coeff_->form_density_rhf(nocc_);
  aodensity = aodensity_->distmatrix();

  // starting SCF iteration
  shared_ptr<const Matrix> densitychange = aodensity_;

  for (int iter = 0; iter != max_iter_; ++iter) {
    Timer pdebug(1);

#ifndef DISABLE_SERIALIZATION
    if (restart_) {
      stringstream ss; ss << "scf_" << iter;
      OArchive archive(ss.str());
      archive << static_cast<Method*>(this);
    }
#endif

    if (!dofmm_) {
      if (!dodf_) {
        previous_fock = make_shared<Fock<0>>(geom_, previous_fock, densitychange, schwarz_);
        mpi__->broadcast(const_pointer_cast<Matrix>(previous_fock)->data(), previous_fock->size(), 0);
      } else {
        previous_fock = occupied_fock(true);
      }
    } else {
      previous_fock = compute_Fock_FMM(aodensity_, make_shared<const Matrix>(coeff_->slice(0, nocc_)));
    }
    shared_ptr<const DistMatrix> fock = previous_fock->distmatrix();

    energy_  = 0.5*aodensity->dot_product(*hcore+*fock) + geom_->nuclear_repulsion();
    if (iter == 0) report_initial();

    pdebug.tick_print("Fock build");

    auto error_vector = residual ? residual->distmatrix()
                                 : make_shared<const DistMatrix>(*fock**aodensity**overlap - *overlap**aodensity**fock);
    const double error = error_vector->rms();

    cout << indent << setw(5) << iter << setw(20) << fixed << setprecision(8) << energy_ << "   "
                                      << setw(17) << error << setw(15) << setprecision(2) << scftime.tick() << endl;

    if (error < thresh_scf_) {
      if (final_fock) *final_fock = previous_fock;
      cout << indent << endl << indent << "  * SCF iteration converged." << endl << endl;
      if (backend || idata_->get<bool>("report_scf", false)) report_convergence(error, iter+1);
      if (do_grad_) half_ = dynamic_pointer_cast<const Fock<1>>(previous_fock)->half();

      break;
    } else if (iter == max_iter_-1) {
      if (backend) throw runtime_error("Accelerated RHF did not converge");
      cout << indent << endl << indent << "  * Max iteration reached in SCF." << endl << endl;
      break;
    }

    if (diis_ || iter >= diis_start_) {
      fock = diis_->extrapolate({fock, error_vector});
      pdebug.tick_print("DIIS");
    }

    DistMatrix intermediate(*coeff % *fock * *coeff);

    if (levelshift_)
      levelshift_->shift(intermediate);

    diagonalize(intermediate);
    pdebug.tick_print("Diag");

    coeff = make_shared<const DistMatrix>(*coeff * intermediate);
    coeff_ = make_shared<const Coeff>(*coeff->matrix());

    if (!dodf_) {
      shared_ptr<const Matrix> new_density = coeff_->form_density_rhf(nocc_);
      densitychange = make_shared<Matrix>(*new_density - *aodensity_);
      aodensity_ = new_density;
    } else {
      aodensity_ = coeff_->form_density_rhf(nocc_);
    }
    aodensity = aodensity_->distmatrix();
    pdebug.tick_print("Post process");
  }
  if (!geom_->external() && multipole_print_ && dodf_) aodensity_ = aodensity->matrix();
  finish_rhf(aodensity_);
}

void RHF::report_initial() const {
  if (!idata_->get<bool>("report_scf", false)) return;
  ostringstream report;
  report << setprecision(17) << "  RHF_INITIAL energy=" << energy_;
  cout << report.str() << endl;
}

void RHF::report_convergence(double residual, int iterations) const {
  ostringstream report;
  report << setprecision(17) << "  RHF_THRESH scf=" << thresh_scf_ << " overlap=" << thresh_overlap_
         << "\n  RHF_RESULT energy=" << energy_ << " residual=" << residual << " iterations=" << iterations;
  cout << report.str() << endl;
}

void RHF::finish_rhf(shared_ptr<const Matrix> density) {
  if (!geom_->external() && multipole_print_) {
    Multipole mu(geom_, density, multipole_print_);
    scf_dipole_ = mu.compute();
    if (dma_print_ > 0) {
      SphMultipole smu(geom_, density, dma_print_);
      smu.compute();
    }
  }

  // print out orbital populations, if needed
  if (idata_->get<bool>("pop", false)) {
    cout << "    * Printing out population analysis to rhf.log" << endl;
    Muffle muf ("rhf.log");
    population_analysis(geom_, *coeff_, overlap_);
  }
}


shared_ptr<const Reference> RHF::conv_to_ref() const {
  auto out = make_shared<Reference>(geom_, coeff(), nocc(), 0, coeff_->mdim()-nocc(), vector<double>{energy_});
  out->set_eig(eig_);
  return out;
}


// FMM
shared_ptr<const Matrix> RHF::compute_Fock_FMM(shared_ptr<const Matrix> density, shared_ptr<const Matrix> ocoeff) {

  shared_ptr<const Matrix> Kff_rj;
  shared_ptr<const Matrix> Knf;
  if (!fmmK_) {
    Kff_rj = fmm_->compute_K_ff(ocoeff, overlap_);
    Knf = fmm_->compute_Fock_FMM_K(density);
  } else {
    Kff_rj = fmmK_->compute_K_ff(ocoeff, overlap_);
    Knf = fmmK_->compute_Fock_FMM_K(density);
  }

  shared_ptr<const Matrix> krs = hcore_->clone();
  if (ocoeff) {
    auto Knf_rj = make_shared<const Matrix>(*Knf * *ocoeff);
    auto krj = make_shared<const Matrix>(*Knf_rj - *Kff_rj);
    auto kij = make_shared<const Matrix>(*ocoeff % *krj);
    auto sc = make_shared<const Matrix>(*overlap_ * *ocoeff);
    auto sck = make_shared<const Matrix>(*sc ^ *krj);
    krs = make_shared<const Matrix>(*sck + *(sck->transpose()) - *sc * (*kij ^ *sc));
  }
  shared_ptr<const Matrix> fock_J = fmm_->compute_Fock_FMM_J(density);

  return make_shared<const Matrix>(*hcore_ + *fock_J + *krs);
}
