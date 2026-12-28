// SPDX-License-Identifier: GPL-3.0-or-later
// One-rank checks of the aibj denominator, target storage and the joint
// orthogonal action against the all-pairs SMITH queues. --gpu requires
// the device action and both transforms to agree with their host paths.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <src/global.h>
#include <src/wfn/get_energy.h>
#include <src/smith/caspt2/CASPT2.h>
#include <src/smith/caspt2/msmr_residual.h>
#include <src/smith/smith_opt_config.h>

using namespace bagel;
using namespace bagel::SMITH;

struct Check : CASPT2::CASPT2 {
  using CASPT2::CASPT2;

  void check_action(bool device) {
    using Basis = Orthogonal_Basis;
    using MT = MultiTensor_<double>;
#ifdef BAGEL_CUDA
    gpu::Caspt2Device select(0,device);
#endif
    auto amp = std::make_shared<Basis>(info_,closed_,active_,virt_,eig_,e0all_,fockact_,denom_,false,true);
    auto out = std::make_shared<Basis>(*amp,true,true,Basis::SolverDenominators::share_read_only_deferred);
    const auto det = info_->ciwfn()->det();
    bagel::SMITH::CASPT2::MsmrResidual joint;
    double worst = 0.;
    int checked = 0;
    double gpu_project=0., gpu_expand=0., gpu_apply=0.;
    auto compare=[](MT& test, const MT& reference, double& peak) {
      test.ax_plus_y(-1.,reference);
      const double error=test.norm();
      if (!(error<=1.e-11)) throw std::runtime_error("MS-MR GPU differs from host");
      peak=std::max(peak,error);
    };
    for (int k=0; k<nstates_; ++k) {
      amp->prepare_target(k);
      out->prepare_target(k,amp.get());
      if (!k && !joint.init(*f1_,*denom_,*amp,closed_,active_,virt_,
                             det->nelea()+det->neleb(),info_->shift()*info_->shift()))
        throw std::runtime_error("missing joint action");
      auto source = std::make_shared<MT>(nstates_);
      for (int j=0; j<nstates_; ++j) {
        set_rdm(j,k);
        s = source->at(j) = init_residual();
        s->zero();
        auto queue = make_sourceq(false,j==k);
        while (!queue->done()) queue->next_compute();
      }
      // Compare both complete transforms with the same all-reference input.
      auto cfg = smith_opt::active_config();
      std::shared_ptr<MT> orth, red;
      for (bool enabled : {false, true}) {
        cfg.pt2_fuse_other = enabled;
        smith_opt::ScopedSmithOptGuard guard(cfg);
        amp->transform_to_orthogonal(source,k);
        auto raw = amp->transform_to_redundant(k);
        if (!enabled) {
          orth = amp->data(k)->copy();
          red = raw;
        } else {
          orth->ax_plus_y(-1., *amp->data(k));
          red->ax_plus_y(-1., *raw);
          const double do_norm = orth->norm(), dr_norm = red->norm();
          if (!(do_norm <= 1.e-11 && dr_norm <= 1.e-11))
            throw std::runtime_error("parallel MS-MR transforms differ from the full tensors");
          std::cout << "MSMR_TRANSFORM_CHECK state=" << k << " orth_error=" << std::scientific
                    << do_norm << " red_error=" << dr_norm << std::endl;
        }
      }
      auto x = amp->data(k);
      auto seed = x->copy();
      auto y = x->clone();
      if (device) {
        if (!joint.project(*out,active_,k,*source)) throw std::runtime_error("GPU source fallback");
        compare(*out->data(k),*seed,gpu_project);
#ifdef BAGEL_CUDA
        gpu::a1::Joint::Run run;
        if (joint.solve(k,*seed,*seed,200,1.,1.e-12,run))
          throw std::runtime_error("aliased GPU solve accepted");
        for (int limit:{1,200}) {
          if (!joint.solve(k,*seed,*x,limit,1.,1.e-12,run) || run.errors.empty())
            throw std::runtime_error("GPU MS-MR solve fallback");
          const auto steps=run.errors.size()+run.corrections;
          if (steps>size_t(limit) || ((limit==1)!=(run.full>=1.e-12)))
            throw std::runtime_error("MS-MR iteration budget ignored");
          auto raw=amp->transform_to_redundant(k);
          auto residual=std::make_shared<MT>(nstates_);
          for (int j=0; j<nstates_; ++j) {
            r=residual->at(j)=init_residual();
            r->zero();
            for (int i=0; i<nstates_; ++i) {
              set_rdm(j,i);
              e0_=e0all_[k];
              t2=raw->at(i);
              auto queue=make_residualq(false,j==i);
              while (!queue->done()) queue->next_compute();
              diagonal(r,t2,j==i);
            }
          }
          out->transform_to_orthogonal(residual,k);
          out->add_shift(amp,k);
          out->data(k)->ax_plus_y(1.,*seed);
          const double err=out->data(k)->norm();
          double device_energy=run.energy[7];
          for (int j=0;j<7;++j) device_energy+=run.energy[j];
          std::ostringstream silent;
          auto b=std::make_shared<Basis>(*amp,true,true,Basis::SolverDenominators::share_read_only_deferred);
          b->prepare_target(k,amp.get());
          b->data(k)=seed;
          const double host_energy=amp->print_convergence(b,out,k,0,err,0.,&silent);
          if (!(run.full>=0.) || ((limit==1)!=(err>=1.e-12)) ||
              !(std::abs(err-run.full)<1.e-13) || !(std::abs(device_energy-host_energy)<1.e-13))
            throw std::runtime_error("GPU Schur solve violates all-pairs equations");
          std::cout<<"MSMR_SOLVE_CHECK state="<<k<<" steps="<<steps
                   <<" projected="<<run.errors.back()<<" all_pairs="<<err
                   <<" gpu_all_pairs="<<run.full<<" energy_error="<<std::abs(device_energy-host_energy)<<std::endl;
        }
#endif
      }
      // Exercise the full physical source and then one sector at a time.
      // Seed each external block, even when its physical source vanishes.
      for (int sector=-1; sector<int(x->nref()); ++sector) {
        x->zero();
        if (sector<0) x->ax_plus_y(1.,*seed);
        else x->at(sector)->ax_plus_y(1.,seed->at(sector<7 ? sector : 7+k));
        const double norm = x->norm();
        if (norm<1.e-13) continue;
        x->scale(1./norm);
        auto raw = amp->transform_to_redundant(k);
        if (device) {
          auto expanded=raw->clone();
          if (!joint.expand(*amp,active_,k,*expanded)) throw std::runtime_error("GPU expansion fallback");
          compare(*expanded,*raw,gpu_expand);
        }
        auto image = std::make_shared<MT>(nstates_);
        for (int j=0; j<nstates_; ++j) {
          r = image->at(j) = init_residual();
          r->zero();
          for (int i=0; i<nstates_; ++i) {
            set_rdm(j,i);
            e0_ = e0all_[k];
            t2 = raw->at(i);
            auto queue = make_residualq(false,j==i);
            while (!queue->done()) queue->next_compute();
            diagonal(r,t2,j==i);
          }
        }
        out->transform_to_orthogonal(image,k);
        if (device) {
          auto reference=out->data(k)->copy();
          if (!joint.project(*out,active_,k,*image)) throw std::runtime_error("GPU residual fallback");
          compare(*out->data(k),*reference,gpu_project);
          out->data(k)=std::move(reference);
        }
        out->add_shift(amp,k);
        y->zero();
        y->ax_plus_y(1.,*x);
        x->scale(2.);
        if (joint.apply(k,*x,*x,.5) || joint.apply(nstates_,*x,*y,.5))
          throw std::runtime_error("invalid joint input accepted");
        if (!joint.apply(k,*x,*y,.5) || !(std::abs(x->norm()-1.)<=1.e-12))
          throw std::runtime_error("joint normalization failed");
#ifdef BAGEL_CUDA
        if (device) {
          if (!joint.gpu_action_active()) throw std::runtime_error("GPU joint action fallback");
          gpu::Caspt2Device cpu(0,false);
          auto host=y->clone();
          if (!joint.apply(k,*x,*host)) throw std::runtime_error("host joint action failed");
          compare(*host,*y,gpu_apply);
        }
#endif
        y->ax_plus_y(-1.,*out->data(k));
        const double error = y->norm();
        if (!std::isfinite(error) || error>1.e-11)
          throw std::runtime_error("joint action differs from the full residual queue");
        worst = std::max(worst,error);
        ++checked;
      }
      out->release_target(k);
      amp->release_target(k);
    }
    if (checked!=nstates_*(8+nstates_)) throw std::runtime_error("incomplete LiH action coverage");
    std::cout << "MSMR_ACTION_CHECK vectors=" << checked << " max_norm_error="
              << std::scientific << worst << std::endl;
    if (device)
      std::cout << "MSMR_GPU_CHECK vectors=" << checked << " project=" << gpu_project
                << " expand=" << gpu_expand << " action=" << gpu_apply << std::endl;
  }

  void check_target_storage(const Orthogonal_Basis& eager) {
    using Basis = Orthogonal_Basis;
    const auto deferred = Basis::SolverDenominators::share_read_only_deferred;
    Basis source(info_,closed_,active_,virt_,eig_,e0all_,fockact_,denom_,true,true);
    Basis amplitude(source,true,false,deferred), residual(source,true,true,deferred);
    auto reject = [](auto fn) {
      try { fn(); } catch (const std::logic_error&) { return; }
      throw std::runtime_error("unexpected access to an inactive MS-MR target");
    };
    reject([&] { amplitude.prepare_target(0,&source); });
    reject([&] { source.denom(0); });
    reject([&] { source.prepare_target(nstates_); });

    // Start with the second target and revisit it to catch stale state-0 assumptions.
    for (int k : {1,0,1}) {
      source.prepare_target(k);
      reject([&] { source.prepare_target(1-k); });
      reject([&] { residual.prepare_target(1-k,&source); });
      amplitude.prepare_target(k,&source);
      residual.prepare_target(k,&source);
      if (source.denom(k) != amplitude.denom(k) || source.denom(k) != residual.denom(k) ||
          source.data(k) == amplitude.data(k) || source.data(k) == residual.data(k) ||
          amplitude.data(k) == residual.data(k))
        throw std::runtime_error("incorrect MS-MR denominator or data sharing");
      for (auto* basis : {&source,&amplitude,&residual}) {
        if (basis->has_materialized_denom() || basis->data(1-k) || !basis->data(k) ||
            basis->data(k)->size() - basis->data(k)->nref() != basis->target_elements())
          throw std::runtime_error("incorrect MS-MR target allocation");
        reject([&] { basis->denom(1-k); });
      }
      auto diff = source.denom(k)->copy();
      diff->ax_plus_y(-1., *eager.denom(k));
      if (diff->norm() != 0.) throw std::runtime_error("MS-MR denominators changed");
      std::weak_ptr<MultiTensor_<double>> denominator = source.denom(k);
      std::weak_ptr<MultiTensor_<double>> state = amplitude.data(k);
      source.release_target(k);
      if (denominator.expired()) throw std::runtime_error("shared MS-MR denominator released too soon");
      amplitude.release_target(k);
      residual.release_target(k);
      if (!denominator.expired() || !state.expired() || source.data(k) || residual.data(k))
        throw std::runtime_error("MS-MR target retained after release");
    }
    std::cout << "MSMR_STORAGE_CHECK elements=" << source.target_elements() << " passed" << std::endl;
  }

  double run() {
    if (nstates_ != 2 || !(std::abs(e0all_[0] - e0all_[1]) > 1.e-6) ||
        !closed_.size() || !virt_.size() || !info_->shift_imag() || !info_->shift())
      throw std::runtime_error("need two distinct Fock roots, nonempty aibj and an imaginary shift");
    auto amp = std::make_shared<Orthogonal_Basis>(info_, closed_, active_, virt_, eig_,
                                                   e0all_, fockact_, denom_, false);
    if (!info_->sssr()) check_target_storage(*amp);
    const auto i = closed_.front(), a = virt_.front();
    auto ones = init_amplitude();
    ones->zero();
    const auto size = ones->get_size(i,a,i,a);
    if (!size) throw std::runtime_error("empty test tile");
    auto block = std::make_unique<double[]>(size);
    std::fill_n(block.get(), size, 1.);
    ones->put_block(block,i,a,i,a);
    double err = 0.;
    for (int k=0; k<nstates_; ++k) {
      e0_ = e0all_[k];
      for (int j=0; j<nstates_; ++j) {
        if (info_->sssr() && j != k) continue;
        const auto pos = Excitations::aibj + (info_->sssr() ? 0 : j);
        auto values = ones->get_block(i,a,i,a);
        amp->data(k)->at(pos)->put_block(values,i,a,i,a);
        const auto d = amp->denom(k)->at(pos)->get_block(i,a,i,a);
        const auto t = amp->transform_to_redundant(k)->at(j)->get_block(i,a,i,a);
        auto image = init_residual();
        image->zero();
        set_rdm(j,j);
        diagonal(image,ones,true);
        const auto r = image->get_block(i,a,i,a);
        for (size_t p=0; p<size; ++p) {
          const double delta = r[p] / 4.;
          if (!std::isfinite(delta) || !std::isfinite(d[p]) || !std::isfinite(t[p]))
            throw std::runtime_error("nonfinite aibj element");
          err = std::max({err, std::abs(d[p]-delta), std::abs(t[p]-delta)});
        }
      }
    }
    return err;
  }
};

int main(int argc, char** argv) try {
  const bool device=argc==3 && std::string(argv[1])=="--gpu";
  if (argc!=2 && !device) throw std::runtime_error("usage: check_msmr [--gpu] lih-xms-chain.json");
#ifndef BAGEL_CUDA
  if (device) throw std::runtime_error("--gpu requires a CUDA build");
#endif
  static_variables();
  const auto job = PTree(std::string(argv[device ? 2 : 1])).get_child("bagel");
  if (mpi__->size() != 1 || job->size() != 3)
    throw std::runtime_error("expected one MPI rank and the three-block LiH test input");
  auto it = job->begin();
  const auto geom = std::make_shared<const Geometry>(*it++);
  const auto hf = std::get<1>(get_energy("hf",*it++,geom,nullptr));
  const auto methods = (*it)->get_child("method");
  if (methods->size() != 1) throw std::runtime_error("expected a single reference method");
  const auto cas = std::make_shared<PTree>(**methods->begin());
  auto smith = cas->get_child("smith");
  cas->put("title","casscf");
  cas->erase("smith");
  cas->erase("smith_opt");
  cas->put("casscf_opt.gpu.enabled",false);
  const auto ref = std::get<1>(get_energy("casscf",cas,geom,hf));
  bool pass = true;
  for (bool sssr : {true,false}) {
    smith->put("sssr",sssr);
    auto info = std::make_shared<const SMITH_Info<double>>(ref,smith);
    Check probe(info);
    for (bool parallel : {false,true}) {
      smith_opt::SmithOptConfig config;
      config.parallel_ortho_diag = parallel;
      config.ortho_fast_kernels = parallel;
      config.pt2_denom = parallel ? 2 : 0;  // Only SS-SR can use the denominator view.
      smith_opt::ScopedSmithOptGuard guard(config);
      const double err = probe.run();
      std::cout << "AIBJ_CHECK sssr=" << sssr << " parallel=" << parallel
                << " max_error=" << std::scientific << err << std::endl;
      pass = pass && err < 1.e-11;
    }
    if (!sssr) {
      smith_opt::SmithOptConfig config;
      config.enabled = config.local_rma = true;
      config.solver_mem_opt = config.share_solver_denom = true;
      config.orth_residual = "on";
      config.aibj_schur = "auto";
      config.auto_codegen = 2;
      smith_opt::ScopedSmithOptGuard guard(config);
#ifdef BAGEL_CUDA
      gpu::Caspt2Device select(0,device);
#endif
      Check(info).check_action(device);
    }
  }
  return pass ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 2;
}
