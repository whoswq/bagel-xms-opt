// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/ci/fci/knowles.h>
#include <src/ci/fci/native_csf/table_free.h>
#include <src/multi/casscf/cuda/ci/capacity.h>
#include <src/multi/casscf/cuda/ci/table_free.h>
#include <src/multi/casscf/cuda/ci/table_free_guess.h>
#include <src/multi/casscf/cuda/ci/tiled/budget.h>

namespace bagel {

// The orbital optimizer and MOFile are the standard ones. Only the CI
// columns, action and density reconstruction use an implicit singlet graph.
class TableFreeFCI final : public KnowlesHandy {
  std::unique_ptr<gpu::TableFreeCI> solver_;
  gpu::TableFreeResult latest_;
  native_csf::TableFreeRoots accepted_;
  size_t solves_=0;
public:
  TableFreeFCI(std::shared_ptr<const PTree> input,std::shared_ptr<const Geometry> geom,
               std::shared_ptr<const Reference> ref,int closed,int active,double fraction,size_t host_limit)
    : KnowlesHandy(input,geom,ref,closed,active,-1,true) {
    if (nelea_!=neleb_ || jop_->hz())
      throw std::invalid_argument("Tiled CI requires a spatial singlet");
    solver_=gpu::make_table_free_ci(active,nelea_+neleb_,nstate_,gpu::table_free_singlet_guess,
                                    fraction,host_limit);
  }

  void compute() override {
    last_fci_max_rms_valid_=false;
    latest_=solver_->solve(jop_->mo1e_ptr(),jop_->mo2e_ptr(),
        geom_->nuclear_repulsion()+jop_->core_energy(),max_iter_,thresh_,
        accepted_ ? accepted_->data() : nullptr);
    energy_=latest_.energies;
    last_fci_max_rms_=latest_.rms;
    last_fci_max_rms_valid_=true;
    last_dav_sigma_calls_=latest_.actions;
    last_audit_sigma_calls_=latest_.audits;
    std::printf("NATIVE_CSF_FCI_DONE roots=%d iterations=%d true_max_rms=%.16e threshold=%.16e\n",
                nstate_,latest_.iterations,last_fci_max_rms_,thresh_);
    ++solves_;
  }
  void compute_rdm12() override {
    const size_t k=norb_*norb_;
    if (!latest_.roots || latest_.one.size()!=k || latest_.two.size()!=k*k)
      throw std::logic_error("Missing audited singlet densities");
    rdm1_av_=std::make_shared<RDM<1>>(norb_);
    rdm2_av_=std::make_shared<RDM<2>>(norb_);
    std::copy_n(latest_.one.data(),k,rdm1_av_->data());
    std::copy_n(latest_.two.data(),k*k,rdm2_av_->data());
  }
  void begin_correction() { solver_->begin_correction(); }
  void accept() { accepted_=latest_.roots; }
  void finish() {
    // Restore the unrotated densities of the final audited CSF columns.
    // The subsequent semicanonical step changes only inactive/external MOs.
    compute_rdm12();
    if (nstate_==1) {
      rdm1_->emplace(0,0,rdm1_av_);
      rdm2_->emplace(0,0,rdm2_av_);
    }
    accepted_.reset();
    solver_.reset();
    std::printf("  CUDA_CI rows=%zu solves=%zu tiled=1\n",latest_.rows,solves_);
  }
  std::shared_ptr<const CIWfn> conv_to_ciwfn() const override {
    return native_csf::with_table_free_roots(FCI::conv_to_ciwfn(),latest_.roots);
  }
};
}
