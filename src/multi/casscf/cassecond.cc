//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: cassecond.cc
// Copyright (C) 2016 Quantum Simulation Technologies, Inc.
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

#include <src/util/math/aughess.h>
#include <src/util/math/step_restrict_bfgs.h>
#include <src/util/namd/atomic_following_transport.h>
#include <src/util/parallel/thread_budget.h>
#include <src/scf/hf/fock.h>
#include <src/multi/casscf/qvec.h>
#include <src/multi/casscf/cassecond.h>
#include <src/casopt/config.h>
#include <src/casopt/context.h>
#include <src/casopt/pt2_handoff.h>
#include <src/casopt/denominator.h>
#include <src/casopt/df_projected.h>
#include <src/casopt/df_store.h>
#include <src/df/cuda/resident_df.h>
#include <src/multi/casscf/cuda/options.h>
#include <src/multi/casscf/cuda/ci/ci.h>
#include <src/multi/casscf/cuda/ci/plan.h>
#include <src/multi/casscf/cuda/ci/trust_region.h>
#ifdef BAGEL_CUDA
#include <src/multi/casscf/table_free_fci.h>
#include <src/smith/caspt2/solver_budget.h>
#include <src/util/cuda/resources.h>
#endif
#include <src/ci/fci/csf_sigma.h>
#include <future>
#include <src/casopt/profile.h>
#include <src/casopt/relaxed_hessian.h>
#include <src/casopt/csf_relaxed_hessian.h>
#include <src/casopt/thc_exchange.h>
#include <src/casopt/trust_region.h>
#include <src/casopt/orbital_extrapolation.h>
#include <src/prop/hyperfine.h>
#include <src/prop/multipole.h>

using namespace std;
using namespace bagel;

void CASSecond::compute() {
  // Closed-active rotations remain when the virtual space is empty.
  assert(nact_ && (nvirt_ || nclosed_));
  Timer timer;

  // Kreplin-inspired reduced-space quasi-Newton option.  The CI problem is fully solved at
  // every macro iteration, and the reduced orbital gradient is updated with
  // a trust-region limited BFGS inverse Hessian.  This retains the orbital-CI
  // coupling in the reduced energy surface while avoiding repeated explicit
  // Hessian-vector contractions.
  const string optimizer = idata_->get<string>("optimizer", "trah");
  const bool use_bfgs = optimizer == "bfgs" || optimizer == "kreplin";
  if (optimizer != "trah" && !use_bfgs)
    throw runtime_error("unknown CASSCF optimizer: " + optimizer + ". Available: trah, kreplin, bfgs");
  shared_ptr<SRBFGS<RotFile>> bfgs;
  shared_ptr<Matrix> bfgs_x;
  shared_ptr<RotFile> bfgs_coord;
  shared_ptr<Coeff> bfgs_previous_coeff;
  shared_ptr<const Dvec> bfgs_previous_ci_guess;
  vector<double> bfgs_energy;
  const int bfgs_memory = idata_->get<int>("bfgs_memory", 8);
  const double bfgs_radius = idata_->get<double>("bfgs_trust_radius", 0.4);
  const double bfgs_fallback_thresh = idata_->get<double>("bfgs_fallback_thresh", 1.0e-4);
  bool bfgs_active = use_bfgs;
  double bfgs_previous_energy = 0.0;

  const casopt::CasOptConfig casopt_cfg = casopt::parse_config(idata_);
  casopt::ScopedConfigGuard casopt_cfg_guard(casopt_cfg);
  casopt::CasMacroProfile casopt_prof;
  const double t_cas_all0 = casopt_cfg.profile ? casopt::now_sec() : 0.0;
  auto leased_df = dynamic_pointer_cast<const gpu::ResidentDF>(geom_->df());
  if (leased_df && !leased_df->available()) leased_df.reset();
  const bool single_rank_df = mpi__->size() == 1 && geom_->df() && (leased_df || geom_->df()->block().size() == 1);

  // Milestone 2: Geometry-lifetime packed upper-triangle whitened DF store & reusable micro scratch (freed before CASPT2/grad!)
  casopt::PackedWhitenedDF packed_df;
  casopt::CasMicroScratch micro_scratch;
  bool on_device = false;
  bool tiled_ci = false;
  if (casopt_cfg.enabled && casopt_cfg.df_store == "packed_whitened" && single_rank_df) {
    const int q_df = static_cast<int>(geom_->df()->naux());
    const int n_df = static_cast<int>(geom_->df()->nindex1());
    const size_t need_bytes = casopt::PackedWhitenedDF::packed_bytes(q_df, n_df);
    size_t budget_bytes = static_cast<size_t>(casopt_cfg.memory_mib) * 1024ULL * 1024ULL / 2ULL;
    if (!casopt_cfg.memory_mib_set) {
      const auto mem_snap = thread_budget::query_memory_snapshot();
      if (mem_snap.available_bytes > 0) {
        constexpr size_t kMinAutoBytes = static_cast<size_t>(4096) * 1024 * 1024;
        constexpr size_t kMaxAutoBytes = static_cast<size_t>(16384) * 1024 * 1024;
        const size_t min_bytes = std::min<size_t>(kMinAutoBytes, mem_snap.available_bytes / 2);
        budget_bytes = std::max<size_t>(min_bytes, std::min<size_t>(kMaxAutoBytes, mem_snap.available_bytes / 4));
      }
    }
    // The metric shares the orbital workspace during device initialization.
#ifdef BAGEL_CUDA
    if (idata_->get_child_optional("_gpu") && size_t(q_df) <= size_t(n_df)*(nclosed_+nact_)) {
      on_device = true;
      packed_df.owner_df = geom_->df().get();
      packed_df.q = q_df;
      packed_df.n = n_df;
      packed_df.m = size_t(n_df)*(n_df+1)/2;
    }
#endif
    if (!on_device && need_bytes <= budget_bytes) {
      const double ts0 = casopt::now_sec();
      packed_df.build(*geom_->df(), casopt_cfg.df_pair_tile);
      const double ts1 = casopt::now_sec();
      casopt_prof.setup_total += ts1 - ts0;
      if (mpi__->rank() == 0) {
        cout << "    * CASOPT PackedWhitenedDF built: " << fixed << setprecision(1)
             << (static_cast<double>(need_bytes) / (1024.0 * 1024.0)) << " MiB in "
             << setprecision(3) << (ts1 - ts0) << " s" << endl;
      }
    } else if (!on_device && mpi__->rank() == 0) {
      cout << "    * CASOPT PackedWhitenedDF skipped (needs "
           << (need_bytes / (1024ULL * 1024ULL)) << " MiB > budget "
           << (budget_bytes / (1024ULL * 1024ULL)) << " MiB); using raw DF fallback" << endl;
    }
  }
#ifdef BAGEL_CUDA
  std::future<void> csf_setup;
  gpu::CasGpuOptions options;
  bool device_csf = false;
  shared_ptr<TableFreeFCI> tiled_fci;
  const bool direct_csf=gpu::plan::DirectCsfScope::active();
  if (direct_csf && (!idata_->get_child_optional("_gpu") || fci_))
    throw invalid_argument("Direct CSF reference requires a fresh CUDA CASSCF calculation");
  if (auto gpu_opt = idata_->get_child_optional("_gpu")) {
    options = gpu::CasGpuOptions::parse(*gpu_opt);
#ifndef BAGEL_HAS_GEMMUL8
    if (options.ozaki2) {
      cout << "GPU_FALLBACK stage=casscf reason=gemmul8_unavailable backend=native" << endl;
      options.ozaki2 = false;
    }
#endif
    cout << "  CUDA_CAS_OPTIONS device=" << options.device << " memory_fraction=" << options.fraction
         << " precision=" << options.precision << " preconditioner=" << (options.precision=="fast" ? "adaptive" : "fp64")
         << " ozaki2=" << options.ozaki2 << endl;
    device_csf = options.csf && idata_->get<string>("ci_basis","default") == "csf" && external_rdm_.empty();
    if ((!packed_df.ready && !on_device) || casopt_cfg.hessian != "df_projected" || nclosed_ <= 0 || nact_ <= 0)
      throw runtime_error("CUDA CASSCF requires packed_whitened DF, df_projected and closed and active orbitals");
    const double start = casopt::now_sec();
    const auto df = geom_->df();
    // Overlap reading and indexing the immutable excitation table
    // with device calibration. Keep one worker within the existing budget.
    // The FCI constructor below remains authoritative for all dimensions.
    // Defer any table read which might compete with the orbital workspace.
    // Small tables retain the parallel setup path below.
    const int electrons=geom_->nele()-idata_->get<int>("charge",0)-2*nclosed_;
    const int nspin=idata_->get<int>("nspin",0);
    if (device_csf && (electrons<=0 || electrons>2*nact_ || electrons%2!=nspin))
      throw invalid_argument("Invalid CSF active electron count or spin");
    const bool plan_ci=device_csf && nact_>=2 && nact_<=16 && nstate_>=1 && nstate_<=16 &&
        (nspin==1 || (gpu::plan::tiled_singlet(nact_,electrons) &&
                      (direct_csf || (nact_>=4 && electrons==nact_))));
    // Size optional DF packing against the same graph as the live check
    // below. Reading a table header does not allocate the CI workspace.
    const auto& request=gpu::plan::EnergyScope::request();
    if (direct_csf && (!plan_ci || nspin || request.consumer!=gpu::plan::EnergyConsumer::final))
      throw invalid_argument("Direct CSF reference requires a singlet energy with 2-16 active orbitals");
    gpu::plan::CiCapacity plan{};
    size_t xms_bytes=0;
    if (plan_ci) {
      if (request.consumer==gpu::plan::EnergyConsumer::xms) {
        if (request.frozen<0 || request.frozen>nclosed_ ||
            request.frozen_virtual<0 || request.frozen_virtual>nvirt_)
          throw invalid_argument("Invalid frozen orbital counts in adjacent XMS energy");
        xms_bytes=SMITH::CASPT2::energy_host_bytes(nclosed_-request.frozen,nact_,
            nvirt_-request.frozen_virtual,nstate_);
      }
      plan=gpu::plan::ci_capacity(nact_,electrons,nstate_,direct_csf ? string() : idata_->get<string>("csf_table"),
                                  xms_bytes,request.device_limit,!request.ram);
    }
    if (!plan_ci && device_csf && thread_budget::worker_threads()>1 && nact_<=32) {
      const int n=nact_;
      const int na=(electrons+nspin)/2,nb=(electrons-nspin)/2;
      const size_t ndet=gpu::plan::ci_strings(n,na)*gpu::plan::ci_strings(n,nb);
      if (ndet<=uint64_t(UINT32_MAX)+1) {
        const string path=idata_->get<string>("csf_table");
        csf_setup=std::async(std::launch::async | std::launch::deferred,[n,na,nb,ndet,path]() {
          thread_budget::ScopedWorkerBudget worker(1);
          csf_sigma::cached_operator(csf_rdm4::load(path.c_str(),n,na,nb,ndet));
        });
      }
    }
    // Never advertise a partial triangle to a subsequent PT2 consumer.
    // Budget the optional host copy against live allocations and the job
    // limit, including any derivative AO tensor retained by the geometry.
    size_t spill_bytes = thread_budget::available_extra_worker_bytes(0, 0);
    if (casopt_cfg.memory_mib_set)
      spill_bytes=min(spill_bytes,size_t(casopt_cfg.memory_mib)*1024*1024/2);
    try {
      double df_fraction=options.fraction;
      size_t ci_reserve=direct_csf ? plan.compressed_device : plan.device_reserve();
      if (direct_csf && !leased_df) {
        const size_t available=gpu::ci_available_bytes(options.fraction,options.device);
        df_fraction=plan.direct_df_fraction(options.fraction,available);
        if (!(df_fraction>0.))
          throw gpu::CapacityError("Insufficient device memory for direct CSF and CASSCF orbital buffers");
        ci_reserve=0; // Already included in the lifetime limit, including later cache growth.
        std::printf("  CUDA_CI_DF_BUDGET available=%zu compressed=%zu df_fraction=%.9f\n",
                    available,plan.compressed_device,df_fraction);
      }
      packed_df.device = gpu::make_cas_df(options.device, df_fraction, packed_df.q, packed_df.n,
          nclosed_, nact_, options.ozaki2,
          on_device && !leased_df ? df->block(0)->data() : packed_df.L_tri.data(),
          on_device ? df->data2()->data() : nullptr, nullptr,
          leased_df ? leased_df->take() : gpu::CasDFLease{},
          {&packed_df.L_tri,spill_bytes}, options.precision=="fast",
          ci_reserve);
      packed_df.ready = true;
    } catch (const gpu::CasDFCapacity& error) {
      if (direct_csf) throw;
      // A host DF fallback must not materialize a graph which cannot fit.
      if (plan_ci) {
        const size_t room=cold::available(false);
        if (!plan.ordinary_indices || plan.host>room ||
            (casopt_cfg.memory_mib_set && plan.host>(size_t(casopt_cfg.memory_mib)<<20)))
          throw gpu::CapacityError("Insufficient capacity for host CI after GPU DF allocation failed");
      }
      if (df->block().empty()) throw;
      cout << "  GPU_FALLBACK stage=casscf backend=cpu reason=memory " << error.what() << endl;
      packed_df.release();
      if (csf_setup.valid()) csf_setup.get();
      if (!fci_) initialize_fci();
    }
    if (plan_ci && packed_df.device) {
      size_t host=cold::available(false);
      if (casopt_cfg.memory_mib_set)
        host=min(host,size_t(casopt_cfg.memory_mib)<<20);
      const size_t device=gpu::ci_available_bytes(options.fraction);
      const auto route=direct_csf ? plan.direct_route(host,device) : plan.route(host,device);
      tiled_ci=route==gpu::plan::CapacityRoute::compressed;
      std::printf("  CUDA_CI_CAPACITY route=%s rows=%zu indexed=%d host=%zu device=%zu "
                  "standard_host=%zu standard_device=%zu tiled_host_min=%zu tiled_device_min=%zu xms_host=%zu rdm_min=%zu rdm_limit=%zu ram=%d\n",
                  tiled_ci ? "compressed" : route==gpu::plan::CapacityRoute::standard ? "standard" :
                  route==gpu::plan::CapacityRoute::host ? "host" : "reject",
                  plan.rows,int(plan.ordinary_indices),host,device,plan.host,plan.device,
                  plan.compressed_host,plan.compressed_device,xms_bytes,plan.rdm_device,plan.rdm_limit,int(request.ram));
      std::fflush(stdout);
      if (route==gpu::plan::CapacityRoute::reject)
        throw gpu::CapacityError("Insufficient capacity for compatible CI and requested energy stages");
      if (route==gpu::plan::CapacityRoute::host) {
        std::printf("  CUDA_CI_ROUTE selected=host reason=memory\n");
        device_csf=false;
      }
      if (tiled_ci) {
        if (gpu::plan::EnergyScope::current()==gpu::plan::EnergyConsumer::other ||
            mpi__->size()!=1 || fci_ || !fci_algorithm_->is_knowles() || options.precision!="fast" ||
            max_iter_<=0 || use_bfgs || canonical_ || restart_cas_ || do_hyperfine_ ||
            idata_->get<bool>("restart",false) || idata_->get<bool>("dipoles",false) ||
            (casopt_cfg.optimizer_model!="orbital_ah" && casopt_cfg.optimizer_model!="auto") ||
            casopt_cfg.adaptive_fci_thresh || idata_->get<bool>("only_ints",false) ||
            idata_->get_child_optional("davidson_subspace") || idata_->get_child_optional("nguess") ||
            idata_->get<bool>("casscf_opt.orbital_extrapolation",false) || namd::active_context())
          throw gpu::CapacityError("Insufficient capacity for standard CI and incompatible tiled energy request");
        device_csf=false;
        std::printf("  CUDA_CI_ROUTE selected=tiled available=%zu required_min=%zu\n",
                    device,plan.compressed_device);
      }
    }
    casopt_prof.setup_total += casopt::now_sec() - start;
  }
#endif
  casopt::ScopedPackedDFGuard packed_df_guard(packed_df.ready ? &packed_df : nullptr);

#ifdef BAGEL_CUDA
  if (direct_csf && (!tiled_ci || !packed_df.device))
    throw gpu::CapacityError("No compatible direct CSF device route");
  if (packed_df.device && !fci_) {
    const double start = casopt::now_sec();
    muffle_->mute();
    if (tiled_ci) {
      auto input=make_shared<PTree>(*idata_);
      input->erase("active");
      tiled_fci=make_shared<TableFreeFCI>(input,geom_,ref_,nclosed_,nact_,options.fraction,
          casopt_cfg.memory_mib_set ? size_t(casopt_cfg.memory_mib)<<20 : 0);
      fci_=tiled_fci;
    } else initialize_fci();
    muffle_->unmute();
    if (casopt_cfg.profile) casopt_prof.fci_transform += casopt::now_sec() - start;
  }
#endif

  // The FCI constructor has established the active electron counts. Only
  // upload the static excitation maps once, scoped to this geometry.
  std::unique_ptr<gpu::CasCI> ci_backend;
#ifdef BAGEL_CUDA
  if (packed_df.device && fci_ && device_csf) {
    const double start = casopt::now_sec();
    if (csf_setup.valid()) csf_setup.get();
    const auto det=fci_->det();
    const auto table=csf_rdm4::load(idata_->get<string>("csf_table").c_str(),
                                    nact_,det->nelea(),det->neleb(),det->size());
    const auto op=csf_sigma::cached_operator(table);
    const auto view=[](const csf_rdm4::CSR& csr) {
      return gpu::CiCsr{csr.offsets.data(),csr.columns.data(),csr.values.data(),csr.values.size()};
    };
    if (op->offsets32() && table->ndet()<=size_t(std::numeric_limits<int>::max()))
      ci_backend=gpu::make_cas_ci(nact_,table->ncsf(),table->ndet(),nstate_,
          options.fraction,op->offsets32(),op->columns(),op->values(),
          view(table->excitations()),view(table->transform()),view(table->expansion()),
          {packed_df.device->hardware(),packed_df.n,packed_df.q,nclosed_+nact_,
           options.ci_spectrum,options.precision!="fast"});
    if (!ci_backend) cout << "  CUDA_CI unavailable for this build, shape or memory budget; using host CI" << endl;
    casopt_prof.setup_total += casopt::now_sec() - start;
  }
#endif
  gpu::CasCIScope ci_scope(std::move(ci_backend));

  // Milestone 4: Geometry-lifetime Symmetric AO-THC-K micro-Hessian (freed before CASPT2/grad!)
  casopt::SymmetricAOTHCK thc_k;
  bool thc_sym_checked = false;
  int thc_consec_rejects = 0;
  int thc_total_rejects = 0;
  bool thc_latched_exact = false;
  if (casopt_cfg.enabled && casopt_cfg.hessian == "thc" && single_rank_df) {
    const double tthc0 = casopt::now_sec();
    if (thc_k.build(geom_, casopt_cfg, packed_df.ready ? &packed_df : nullptr, /*keep_D=*/false)) {
      const double tthc1 = casopt::now_sec();
      casopt_prof.setup_total += tthc1 - tthc0;
      if (mpi__->rank() == 0) {
        cout << "    * CASOPT SymmetricAOTHCK built: P=" << thc_k.P
             << " (rank=" << thc_k.rank << ") in " << fixed << setprecision(3)
             << (tthc1 - tthc0) << " s (grid=" << thc_k.build_grid_s
             << "s, fit=" << thc_k.build_fit_s << "s)" << endl;
      }
    }
  }

  if (casopt_cfg.enabled && mpi__->rank() == 0) {
    cout << "    * CASOPT enabled: denom=" << casopt_cfg.denominator
         << " df_store=" << (packed_df.ready ? "packed_whitened" : casopt_cfg.df_store)
         << " active_cache=" << (casopt_cfg.active_cache ? "on" : "off")
         << " hessian=" << casopt_cfg.hessian
         << " optimizer_model=" << casopt_cfg.optimizer_model
         << " adaptive_micro=" << (casopt_cfg.adaptive_micro ? "on" : "off")
         << " adaptive_fci_thresh=" << (casopt_cfg.adaptive_fci_thresh ? "on" : "off")
         << " z_operator=" << casopt_cfg.z_operator << endl;
  }

  // Milestone 3 persistent optimizer state
  const bool want_sosci_lbfgs = casopt_cfg.enabled && single_rank_df && (casopt_cfg.optimizer_model == "so_sci_lbfgs");
  const bool want_relaxed_ah = casopt_cfg.enabled && single_rank_df && (casopt_cfg.optimizer_model == "relaxed_ah");
  const bool want_auto_opt = casopt_cfg.enabled && single_rank_df && (casopt_cfg.optimizer_model == "auto");
  const bool extrapolate = want_auto_opt && casopt_cfg.adaptive_micro && !thc_k.ready &&
      idata_->get<bool>("casscf_opt.orbital_extrapolation", false);
  casopt::OrbitalExtrapolation<RotFile> orbital;
  casopt::SoSciLbfgsState sosci_state(casopt_cfg.trust_radius);
  casopt::AdaptiveMicroControl adapt_ctrl;
  double tr_radius = (casopt_cfg.enabled && (casopt_cfg.adaptive_micro || want_relaxed_ah || want_auto_opt || thc_k.ready))
      ? casopt_cfg.trust_radius : 1.0;
  shared_ptr<Coeff> tr_prev_coeff;
  shared_ptr<const Dvec> tr_prev_ci_guess;
  shared_ptr<const Dvec> sosci_prev_ci_guess;
  vector<double> tr_prev_energies;
  double tr_prev_energy = 0.0;
  double tr_prev_dm = 0.0;
  double tr_prev_step_norm = 0.0;
  bool tr_has_prev = false;
  bool tr_shrunk_recently = false;
  bool ci_sym_checked = false;
  bool basin_locked = false;
  bool auto_schur_disabled = false;
  int auto_schur_indef_count = 0;
  bool prev_ah_valid = false;
  double prev_ah_energy = 0.0;
  double prev_ah_step_norm = 1.0e9;
  double prev_ah_step_max = 1.0e9;
  double prev_ah_lambda = 1.0e9;
  bool prev_grad_valid = false;
  double prev_grad_rms = 1.0e9;
  bool prev_step_used_schur = false;
  bool prev_step_used_csf_schur = false;
  double prev_schur_grad = 1.0e9;
  double prev_schur_macro_sec = 0.0;
  int schur_stall_count = 0;
  double orb_macro_time_sum = 0.0;
  int orb_macro_count = 0;
  double orb_micro_time_sum = 0.0;
  int orb_micro_count = 0;
  double prev_orb_grad = -1.0;
  double orb_rho1 = -1.0;
  double orb_rho2 = -1.0;
  double last_fci_rdm_sec = 0.0;
  const double base_fci_thresh = fci_ ? fci_->thresh() : 1.0e-10;
  double min_fci_thresh=base_fci_thresh, max_fci_thresh=base_fci_thresh;
  double final_orbital_rms=0.;
  struct ScopedFciThreshRestore {
    shared_ptr<FCI_base> fci;
    double base;
    ScopedFciThreshRestore(shared_ptr<FCI_base> f, double b) : fci(move(f)), base(b) {}
    ~ScopedFciThreshRestore() { if (fci) fci->set_thresh(base); }
  } fci_thresh_guard(fci_, base_fci_thresh);
  bool converged = false;
  shared_ptr<const Matrix> final_core,final_active;

  const bool print_ci_all_iters = idata_->get<bool>("print_ci_all_iters", casopt_cfg.print_ci_all_iters);
  int last_macro_iters = 0;
  if (auto* namd_ctx = ::bagel::namd::active_context()) {
    if (fci_ && nact_ && external_rdm_.empty()) {
      if (auto ci_g = namd_ctx->prepare_casscf_ci_guess(geom_, coeff_, fci_->det(), nclosed_, nact_, nstate_))
        fci_->set_next_guess(ci_g);
    }
    if (want_sosci_lbfgs) {
      std::vector<::bagel::namd::BfgsWarmStartPair> ws_pairs;
      double ws_tr = casopt_cfg.trust_radius;
      if (namd_ctx->prepare_casscf_bfgs_warmstart(geom_, coeff_, nclosed_, nact_, nvirt_, ws_pairs, ws_tr)) {
        sosci_state.trust_radius = ws_tr;
        for (auto& p : ws_pairs) {
          casopt::SoSciLbfgsState::Pair sp;
          sp.s = std::move(p.s);
          sp.y = std::move(p.y);
          sp.rho = p.rho;
          sosci_state.history.push_back(std::move(sp));
        }
      }
    }
  }
#ifdef BAGEL_CUDA
  if (packed_df.device && options.ozaki2 && max_iter_ > 0)
    packed_df.device->begin_iterations();
#endif
  muffle_->mute();
  {
  FCI_base::ScopedSuppressCIPrint ci_print_guard(fci_.get(), !print_ci_all_iters);
  for (int iter = 0; iter != max_iter_; ++iter) {
    ++last_macro_iters;
    const double t_macro_wall0 = casopt::now_sec();
    const bool do_prof = casopt_cfg.enabled && casopt_cfg.profile;
    if (do_prof) ++casopt_prof.n_macro;
#ifdef BAGEL_CUDA
    // Switch before rebuilding any pair data for the next accepted point.
    if (packed_df.device && iter && prev_grad_valid && prev_grad_rms<=20.*thresh_) {
      packed_df.device->begin_correction();
      if (tiled_fci) tiled_fci->begin_correction();
    }
#endif
    const casopt::MacroTimer macro_timer{do_prof ? &casopt_prof : nullptr, t_macro_wall0};

    const auto ci_orbitals=coeff_;
    Matrix u_nat(nact_, nact_);
    u_nat.unit();
    // first perform CASCI to obtain RDMs
    bool fci_exact_this_iter = true;
    {
      const double tx0 = do_prof ? casopt::now_sec() : 0.0;
      if (iter) fci_->update(coeff_);
      const double tx1 = casopt::now_sec();
      if (do_prof) casopt_prof.fci_transform += tx1 - tx0;
      // Adaptive early-macro FCI tolerance (opt-in) & endgame FCI tightening:
      //   - When adaptive_fci_thresh is explicitly enabled on early macros
      //     (prev_grad_rms > 20 * thresh_ && !basin_locked): solve FCI to
      //     max(base_fci_thresh, min(1e-6, 1e-3 * prev_grad_rms)).
      //   - Strictly restore exact base_fci_thresh once basin_locked or prev_grad_rms <= 20 * thresh_,
      //     and tighten further near convergence / during coupled-Schur steps.
      double eff_fci_thresh = base_fci_thresh;
      if (casopt_cfg.enabled && iter > 0 && prev_grad_valid) {
        if (prev_grad_rms < 1.0e-5 || prev_step_used_schur) {
          eff_fci_thresh = min(base_fci_thresh, max(1.0e-12, 0.05 * thresh_));
        } else if (casopt_cfg.adaptive_fci_thresh && !basin_locked &&
                   prev_grad_rms > 20.0 * thresh_ && !want_relaxed_ah &&
                   !want_sosci_lbfgs && !bfgs_active) {
          eff_fci_thresh = max(base_fci_thresh, min(1.0e-6, 1.0e-3 * prev_grad_rms));
        }
      }
      fci_exact_this_iter = (eff_fci_thresh <= base_fci_thresh);
      fci_->set_thresh(eff_fci_thresh);
      min_fci_thresh=min(min_fci_thresh,eff_fci_thresh);
      max_fci_thresh=max(max_fci_thresh,eff_fci_thresh);
      Timer fci_time(0);
      if (external_rdm_.empty()) {
        fci_->compute();
        const double rdm_start=do_prof ? casopt::now_sec() : 0.;
        if (do_prof) {
          casopt_prof.fci_solve += rdm_start - tx1;
          casopt_prof.fci_dav_sigmas += fci_->last_fci_davidson_sigma_calls();
          casopt_prof.fci_audit_sigmas += fci_->last_fci_audit_sigma_calls();
        }
        fci_->compute_rdm12();
        if (do_prof) casopt_prof.rdm += casopt::now_sec() - rdm_start;
      } else {
        if (iter != 0)
          throw runtime_error("\"external_rdm\" should be used with maxiter == 1");
        fci_->read_external_rdm12_av(external_rdm_);
      }
      u_nat = run_trans_natorb();
      fci_time.tick_print("FCI and RDMs");
      energy_ = fci_->energy();
      last_fci_rdm_sec = casopt::now_sec() - tx1;
      if (do_prof) casopt_prof.fci_solve_rdm += last_fci_rdm_sec;
    }

    // Milestone 3: Monotone / trust-region acceptance check for SO-SCI L-BFGS
    bool force_exact_ah_this_step = false;
    if (want_sosci_lbfgs && sosci_state.has_prev) {
      const double cur_e = energy_av();
      if (cur_e > sosci_state.prev_energy + 1.0e-10) {
        // Reject energy-increasing step, shrink trust radius, clear L-BFGS memory, and retry!
        coeff_ = sosci_state.prev_coeff;
        if (sosci_prev_ci_guess) fci_->set_next_guess(sosci_prev_ci_guess);
        if (!sosci_state.prev_energies.empty()) energy_ = sosci_state.prev_energies;
        const double prev_sn = sosci_state.last_step ? sosci_state.last_step->norm() : sosci_state.trust_radius;
        sosci_state.trust_radius = max(1.0e-4, 0.5 * min(sosci_state.trust_radius, prev_sn));
        ++sosci_state.consecutive_rejects;
        if (do_prof) ++casopt_prof.rejected;
        sosci_state.clear_history();
        sosci_state.has_prev = false;
        muffle_->unmute();
        if (mpi__->rank() == 0) {
          cout << "    * CASOPT SO-SCI L-BFGS rejected energy-increasing step (dE="
               << scientific << setprecision(2) << (cur_e - sosci_state.prev_energy)
               << "); shrinking trust_radius=" << fixed << setprecision(4) << sosci_state.trust_radius << endl;
        }
        muffle_->mute();
        continue;
      } else {
        const double prev_sn = sosci_state.last_step ? sosci_state.last_step->norm() : 0.0;
        if (prev_sn >= 0.90 * sosci_state.trust_radius && cur_e < sosci_state.prev_energy - 1.0e-12) {
          sosci_state.trust_radius = min(casopt_cfg.trust_radius_max, 1.5 * sosci_state.trust_radius);
        }
        sosci_state.consecutive_rejects = 0;
        // Exact active natural-orbital isometry transport!
        sosci_state.transport_natorb(nclosed_, nact_, nvirt_, u_nat);
      }
    }
    if (want_sosci_lbfgs && sosci_state.consecutive_rejects >= 2) {
      force_exact_ah_this_step = true;
      sosci_state.consecutive_rejects = 0;
      sosci_state.trust_radius = casopt_cfg.trust_radius;
    }

    // Milestone 3: Trust-region ratio check for adaptive_micro / relaxed_ah / auto / thc
    if (!want_sosci_lbfgs && casopt_cfg.enabled &&
        (casopt_cfg.adaptive_micro || want_relaxed_ah || want_auto_opt || thc_k.ready) && tr_has_prev) {
      // Consume previous step record once so transitioning off trust-region cannot read stale history.
      tr_has_prev = false;
      const double dE = energy_av() - tr_prev_energy;
      const double rho = (tr_prev_dm < -1.0e-14) ? (dE / tr_prev_dm) : (dE <= 1.0e-12 ? 1.0 : -1.0);
      if ((dE > 1.0e-8 && rho < casopt_cfg.trust_accept && tr_prev_step_norm > 1.0e-3) ||
          (orbital.applied > 1. && !(dE <= 1.e-9))) {
        if (orbital.applied > 1.) orbital.disabled = true;
        orbital.reset();
        if (do_prof) ++casopt_prof.rejected;
        coeff_ = tr_prev_coeff;
        if (tr_prev_ci_guess) fci_->set_next_guess(tr_prev_ci_guess);
        if (!tr_prev_energies.empty()) energy_ = tr_prev_energies;
        tr_radius = max(0.05, 0.5 * min(tr_radius, tr_prev_step_norm));
        tr_has_prev = false;
        prev_ah_valid = false;
        prev_orb_grad = -1.0;
        prev_step_used_schur = false;
        prev_step_used_csf_schur = false;
        tr_shrunk_recently = true;
        if (thc_k.ready && !thc_latched_exact) {
          ++thc_consec_rejects;
          ++thc_total_rejects;
        }
        muffle_->unmute();
        if (mpi__->rank() == 0) {
          cout << "    * CASOPT trust-region rejected step (dE=" << scientific << setprecision(2) << dE
               << ", rho=" << fixed << setprecision(2) << rho
               << "); shrinking trust_radius=" << setprecision(3) << tr_radius << endl;
        }
        muffle_->mute();
        continue;
      } else if (rho > 0.75 && tr_prev_step_norm >= 0.90 * tr_radius) {
        tr_radius = min(casopt_cfg.trust_radius_max, 1.5 * tr_radius);
        tr_shrunk_recently = false;
        thc_consec_rejects = 0;
      } else if (rho < 0.25 && tr_prev_dm < -1.0e-12) {
        tr_radius = max(0.10, 0.5 * tr_radius);
        tr_shrunk_recently = true;
        thc_consec_rejects = 0;
      } else {
        tr_shrunk_recently = false;
        thc_consec_rejects = 0;
      }
    }

    // A reduced-space quasi-Newton step is accepted only when it lowers the
    // fully optimized CI energy.  If the model fails, restore the preceding
    // orbitals and finish with the robust augmented-Hessian optimizer.
    if (bfgs_active && bfgs_previous_coeff && energy_av() > bfgs_previous_energy + 1.0e-8) {
      if (do_prof) ++casopt_prof.rejected;
      coeff_ = bfgs_previous_coeff;
      if (bfgs_previous_ci_guess) fci_->set_next_guess(bfgs_previous_ci_guess);
      bfgs_active = false;
      bfgs.reset();
      bfgs_x.reset();
      bfgs_coord.reset();
      bfgs_energy.clear();
      cout << "    * BFGS model rejected an energy-increasing step; restoring orbitals and switching to augmented-Hessian optimization" << endl;
      continue;
    }

    const bool use_macro_cache = casopt_cfg.enabled && single_rank_df &&
        (casopt_cfg.active_cache || casopt_cfg.hessian != "native" || casopt_cfg.optimizer_model != "orbital_ah");
    shared_ptr<const Matrix> cfockao;
    shared_ptr<const DFHalfDist> half_1j;
    unique_ptr<casopt::MacroDFCache> macro_cache_ptr(new casopt::MacroDFCache());
    shared_ptr<const Matrix> afockao;
    shared_ptr<const Matrix> qxr_mat;
    shared_ptr<const Matrix> cfock;
    shared_ptr<const Matrix> afock;
    shared_ptr<const RotFile> grad;

    double gradient=0.;
    auto eval_fock_and_grad = [&]() {
      const double tfq0 = do_prof ? casopt::now_sec() : 0.0;
      cfockao = fci_->jop()->core_fock();
      half_1j = nclosed_ ? dynamic_pointer_cast<const Fock<1>>(cfockao)->half() : nullptr;
      macro_cache_ptr.reset(new casopt::MacroDFCache());
      macro_cache_ptr->micro_scratch = &micro_scratch;
      if (use_macro_cache) {
        macro_cache_ptr->build(*geom_, *coeff_, nclosed_, nact_, nvirt_,
                               half_1j, fci_->jop()->mo2e_1ext(),
                               fci_->rdm1_av(), fci_->rdm2_av(),
                               casopt_cfg, packed_df.ready ? &packed_df : nullptr,
                               /*need_pair_caches=*/false, /*need_s_qpp=*/false);
      }
      if (use_macro_cache && casopt_cfg.active_cache) {
        afockao = macro_cache_ptr->afockao;
        qxr_mat = macro_cache_ptr->qxr;
      } else {
        afockao = compute_active_fock(coeff_->slice(nclosed_, nocc_), fci_->rdm1_av());
        qxr_mat = make_shared<Qvec>(coeff_->mdim(), nact_, coeff_, nclosed_, fci_, fci_->rdm2_av());
      }
      const int d = nocc_ + nvirt_;
      const double projection_start=do_prof ? casopt::now_sec() : 0.;
      bool projected = false;
      if (packed_df.device && coeff_->mdim() == d && qxr_mat->ndim() == d && qxr_mat->mdim() == nact_) {
        auto fc = make_shared<Matrix>(d, d);
        auto fa = make_shared<Matrix>(d, d);
        auto g = make_shared<RotFile>(nclosed_, nact_, nvirt_);
        projected = packed_df.device->project_focks(nvirt_, coeff_->data(), cfockao->data(), afockao->data(),
            fci_->rdm1_av()->data(), qxr_mat->data(), fc->data(), fa->data(), g->data(),gradient);
        if (projected) {
          cfock = fc;
          afock = fa;
          grad = g;
        }
      }
      if (!projected) {
        cfock = make_shared<Matrix>(*coeff_ % *cfockao * *coeff_);
        afock = make_shared<Matrix>(*coeff_ % *afockao * *coeff_);
        grad = compute_gradient(cfock, afock, qxr_mat);
        gradient=grad->rms();
      }
      if (do_prof) {
        casopt_prof.fock_core_act_qvec += projection_start - tfq0;
        casopt_prof.gradient += casopt::now_sec() - projection_start;
      }
    };

    eval_fock_and_grad();
#ifdef BAGEL_CUDA
    // A rejected macro step never overwrites the accepted root columns.
    if (tiled_fci) tiled_fci->accept();
#endif

    // check gradient and break if converged (with strict exact-final FCI verification)
    print_iteration(iter, energy_, gradient, timer.tick());
    if (gradient < thresh_) {
      const bool ci_exact_ok = !external_rdm_.empty() ||
          (fci_exact_this_iter && (!fci_->has_fci_max_rms() || fci_->last_fci_max_rms() <= base_fci_thresh));
      bool rebuild = !ci_exact_ok;
#ifdef BAGEL_CUDA
      // A single large drop can cross the threshold without a previous
      // endgame step. Recompute the same orbitals before accepting them.
      if (external_rdm_.empty() && packed_df.device && packed_df.device->begin_correction()) {
        rebuild = true;
        if (tiled_fci) tiled_fci->begin_correction();
      }
#endif
      if (rebuild) {
        // Inline exact-final verification: re-solve FCI at strict base_fci_thresh on current coeff_
        // and re-check the true orbital gradient before accepting convergence.
        if (do_prof && mpi__->rank() == 0) {
          muffle_->unmute();
          cout << "    * CASOPT adaptive FCI exact-final verification re-solve (rms="
               << scientific << setprecision(2) << fci_->last_fci_max_rms()
               << ", thresh_fci=" << base_fci_thresh << ")" << endl;
          muffle_->mute();
        }
        basin_locked = true;
        fci_exact_this_iter = true;
        fci_->set_thresh(base_fci_thresh);
        const double tx0 = do_prof ? casopt::now_sec() : 0.0;
        if (tiled_ci) coeff_=ci_orbitals;
        fci_->update(coeff_);
        const double tx1 = casopt::now_sec();
        if (do_prof) casopt_prof.fci_transform += tx1 - tx0;
        fci_->compute();
        const double rdm_start=do_prof ? casopt::now_sec() : 0.;
        if (do_prof) {
          casopt_prof.fci_solve += rdm_start - tx1;
          casopt_prof.fci_dav_sigmas += fci_->last_fci_davidson_sigma_calls();
          casopt_prof.fci_audit_sigmas += fci_->last_fci_audit_sigma_calls();
        }
        fci_->compute_rdm12();
#ifdef BAGEL_CUDA
        if (tiled_fci) tiled_fci->accept();
#endif
        if (do_prof) casopt_prof.rdm += casopt::now_sec() - rdm_start;
        u_nat = run_trans_natorb();
        energy_ = fci_->energy();
        last_fci_rdm_sec = casopt::now_sec() - tx1;
        if (do_prof) casopt_prof.fci_solve_rdm += last_fci_rdm_sec;
        eval_fock_and_grad();
        print_iteration(iter, energy_, gradient, timer.tick());
      }
      if (gradient < thresh_ && (external_rdm_.empty() ? (!fci_->has_fci_max_rms() || fci_->last_fci_max_rms() <= base_fci_thresh) : true)) {
        if (gpu::active_ci() && nmo_==nocc_+nvirt_ && coeff_->mdim()==nmo_) {
          final_core=cfock;
          final_active=afock;
        }
        converged = true;
        final_orbital_rms=gradient;
#ifdef BAGEL_CUDA
        if (tiled_fci) {
          coeff_=ci_orbitals;
          tiled_fci->finish();
        }
#endif
        if (!print_ci_all_iters && fci_ && external_rdm_.empty()) fci_->print_ci();
        muffle_->unmute();
        cout << endl << "    * Second-order optimization converged. *   " << endl << endl;
        break;
      }
    }
    casopt::MacroDFCache& macro_cache = *macro_cache_ptr;

    // half-transformed integrals & denominator (Milestone 1 + Milestone 2 fused denom/S_Qpp!)
    const double tm0 = do_prof ? casopt::now_sec() : 0.0;
    shared_ptr<const DFHalfDist> half;
    shared_ptr<const DFHalfDist> halfa;
    shared_ptr<const RotFile> denom;
    const bool use_fast_hess = use_macro_cache && casopt_cfg.hessian == "df_projected";
    const bool want_s_qpp = !packed_df.device && use_macro_cache && (casopt_cfg.hessian != "native" || casopt_cfg.optimizer_model != "orbital_ah");

    vector<double> diag_iivv;
    if (casopt_cfg.enabled && casopt_cfg.denominator == "fock_diagonal") {
      const double td0 = do_prof ? casopt::now_sec() : 0.0;
      denom = casopt::compute_denom_fock_diagonal(nclosed_, nact_, nvirt_, cfock, afock, fci_->rdm1_av());
      if (do_prof) casopt_prof.denom_total += casopt::now_sec() - td0;
    } else if (casopt_cfg.enabled && casopt_cfg.denominator == "exact_batched" && single_rank_df) {
      shared_ptr<const DFHalfDist> half_a_1j = use_macro_cache ? nullptr : fci_->jop()->mo2e_1ext()->apply_J();
      if (do_prof) casopt_prof.metric_prep += casopt::now_sec() - tm0;
      casopt::DenomPairs pairs{macro_cache.L_AA, macro_cache.L_AA_G, macro_cache.L_CC,
                               macro_cache.L_CA, macro_cache.L_AC};
      macro_cache.resident_ca = packed_df.device && use_fast_hess && !pairs.copy_cc;
      denom = casopt::compute_denom_exact_batched(
          geom_, coeff_, nclosed_, nact_, nvirt_, half_1j, half_a_1j, cfock, afock,
          fci_->rdm1_av(), fci_->rdm2_av(), casopt_cfg, do_prof ? &casopt_prof : nullptr,
          want_s_qpp ? &macro_cache.S_Qpp : nullptr,
          use_macro_cache && !macro_cache.LA.empty() ? macro_cache.LA.data() : nullptr,
          packed_df.ready ? packed_df.L_tri.data() : nullptr,
          want_sosci_lbfgs ? &diag_iivv : nullptr, packed_df.device.get(),
          packed_df.device && use_fast_hess ? &pairs : nullptr);
    } else {
      half = nclosed_ ? half_1j->apply_J() : nullptr;
      halfa = fci_->jop()->mo2e_1ext()->apply_JJ();
      if (do_prof) casopt_prof.metric_prep += casopt::now_sec() - tm0;
      const double td0 = do_prof ? casopt::now_sec() : 0.0;
      denom = compute_denom(half, half_1j, halfa, cfock, afock);
      if (do_prof) casopt_prof.denom_total += casopt::now_sec() - td0;
    }

    if (bfgs_active && gradient < bfgs_fallback_thresh) {
      bfgs_active = false;
      cout << "    * Switching from trust-region BFGS to augmented-Hessian tail optimization" << endl;
    }

    if (bfgs_active) {
      if (!bfgs) {
        auto initial_denom = denom->copy();
        for (int i = 0; i != initial_denom->size(); ++i) {
          const double d = initial_denom->data(i);
          if (fabs(d) < 1.0e-5)
            initial_denom->data(i) = d < 0.0 ? -1.0e-5 : 1.0e-5;
        }
        bfgs = make_shared<SRBFGS<RotFile>>(initial_denom, bfgs_radius);
        bfgs_x = make_shared<Matrix>(coeff_->mdim(), coeff_->mdim());
        bfgs_x->unit();
        bfgs_coord = make_shared<RotFile>(nclosed_, nact_, nvirt_);
        bfgs_coord->zero();
        cout << "    * Using trust-region BFGS orbital optimizer" << endl;
      }
      bfgs_previous_coeff = make_shared<Coeff>(*coeff_);
      bfgs_previous_ci_guess = fci_->next_guess();
      bfgs_previous_energy = energy_av();

      bfgs_coord = make_shared<RotFile>(bfgs_x->log(8), nclosed_, nact_, nvirt_);
      bfgs_energy.push_back(energy_av());
      const bool reset_bfgs = bfgs->check_step(bfgs_energy, const_pointer_cast<RotFile>(grad), bfgs_coord,
                                                false, bfgs_memory);
      if (reset_bfgs) {
        bfgs = make_shared<SRBFGS<RotFile>>(denom->copy(), bfgs_radius);
        bfgs_energy.clear();
        bfgs_energy.push_back(energy_av());
        bfgs_coord = make_shared<RotFile>(bfgs_x->log(8), nclosed_, nact_, nvirt_);
      }
      auto step = bfgs->more_sorensen_extrapolate(grad, bfgs_coord);

      shared_ptr<const Matrix> a = step->unpack();
      Matrix w(*a * *a);
      VectorB eig(a->ndim());
      w.diagonalize(eig);
      Matrix wc(w);
      Matrix ws(w);
      for (int i = 0; i != a->ndim(); ++i) {
        const double tau = sqrt(fabs(eig(i)));
        blas::scale_n(cos(tau), wc.element_ptr(0, i), wc.ndim());
        blas::scale_n(tau > 1.0e-15 ? sin(tau)/tau : 1.0, ws.element_ptr(0, i), ws.ndim());
      }
      const Matrix R = (wc ^ w) + (ws ^ w) * *a;
      coeff_ = make_shared<Coeff>(*coeff_ * R);
      *bfgs_x = *bfgs_x * R;

      if (iter == max_iter_-1) {
        if (external_rdm_.empty() && !conv_ignore_)
          throw runtime_error("Max iteration reached during the BFGS optimization.");
        cout << endl << "    * Max iteration reached during the BFGS optimization.  Convergence not reached! *   " << endl << endl;
      }
      continue;
    }

    // Milestone 3A: Kreplin-Knowles-Werner (2020) SO-SCI + Two-Loop L-BFGS!
    if (want_sosci_lbfgs && !force_exact_ah_this_step) {
      if (sosci_state.has_prev) {
        sosci_state.push_pair(*grad, casopt_cfg.lbfgs_memory);
      }
      const double tm1 = do_prof ? casopt::now_sec() : 0.0;
      macro_cache.ensure_s_qpp(*geom_, casopt_cfg, packed_df.ready ? &packed_df : nullptr);
      if (do_prof) casopt_prof.metric_prep += casopt::now_sec() - tm1;

      const int max_sosci_micro = min(max_micro_iter_, 24);
      auto solve_sosci_H0_inv = [&](shared_ptr<RotFile> rhs) -> shared_ptr<RotFile> {
        const double rhs_nrm = rhs->norm();
        if (rhs_nrm < 1.0e-30) return rhs->clone();
        const double inner_rad = max(2.0 * casopt_cfg.trust_radius_max, 2.0);
        casopt::TrustRegionAugHess inner_ah(max_sosci_micro, rhs, inner_rad);
        shared_ptr<RotFile> tvec = apply_denom(rhs, denom, 0.001, 1.0);
        if (tvec->norm() < 1.0e-30) tvec = rhs->copy();
        tvec->normalize();
        const double inner_tol = max(1.0e-13, 0.01 * rhs_nrm);
        for (int miter = 0; miter != max_sosci_micro; ++miter) {
          const double tmic0 = do_prof ? casopt::now_sec() : 0.0;
          if (do_prof) ++casopt_prof.n_micro;
          // Exact active 2e Q'+Q'' + Qvec + 1e Fock + exact projected RI-J + exact K_term1 (ZERO AO DF read!)
          shared_ptr<RotFile> sigma = macro_cache.eval_hess_trial_common(
              tvec, *coeff_, cfock, afock, qxr_mat,
              /*include_G_terms=*/true,
              [&](const Matrix& Tc, const Matrix& Ta_g, Matrix& Yc, Matrix& Ya) {
                macro_cache.add_projected_K_term1(Tc, Ta_g, Yc, Ya, do_prof ? &casopt_prof : nullptr);
              },
              do_prof ? &casopt_prof : nullptr);
          // Add exact diagonal of exchange Term 2 on vc (-4 * (ii|vv) * vc) so H_sosci diagonal matches exact DF!
          if (!diag_iivv.empty() && nclosed_ > 0) {
            double* svc = sigma->ptr_vc();
            const double* tvc = tvec->ptr_vc();
            const size_t nvc = static_cast<size_t>(nvirt_) * static_cast<size_t>(nclosed_);
            for (size_t idx = 0; idx < nvc; ++idx) {
              svc[idx] -= 4.0 * diag_iivv[idx] * tvc[idx];
            }
          }
          const double tmic1 = do_prof ? casopt::now_sec() : 0.0;
          shared_ptr<RotFile> residual;
          double lambda, epsilon, stepsize;
          tie(residual, lambda, epsilon, stepsize) = inner_ah.compute_residual(tvec, sigma);
          if (do_prof) {
            const double tmic2 = casopt::now_sec();
            casopt_prof.micro_aughess += tmic2 - tmic1;
            casopt_prof.micro_total += tmic2 - tmic0;
          }
          if (residual->norm() / lambda < inner_tol) break;
          tvec = apply_denom(residual, denom, -epsilon, 1.0 / lambda);
          double nrm = 0.0;
          for (int i = 0; i != 10; ++i) {
            nrm = inner_ah.orthog(tvec);
            if (nrm > 0.25) break;
          }
          if (nrm < 1.0e-12) break;
        }
        shared_ptr<RotFile> x = inner_ah.civec();
        x->scale(-1.0); // inner_ah solves H_eff * x = -rhs => r = -x = +H_eff^{-1} * rhs
        return x;
      };

      const double tupd0 = do_prof ? casopt::now_sec() : 0.0;
      shared_ptr<RotFile> step = sosci_state.compute_step(*grad, solve_sosci_H0_inv);
      sosci_state.prev_coeff = make_shared<Coeff>(*coeff_);
      sosci_prev_ci_guess = fci_->next_guess();
      sosci_state.prev_energies = energy_;
      sosci_state.prev_energy = energy_av();
      sosci_state.last_step = step->copy();
      sosci_state.last_grad = grad->copy();
      sosci_state.has_prev = true;

      const Matrix R = casopt::rotfile_exp_matrix(*step);
      coeff_ = make_shared<Coeff>(*coeff_ * R);
      if (do_prof) casopt_prof.orbital_update += casopt::now_sec() - tupd0;

      continue;
    }

    // Milestone 3B / Wave 3: Coupled Orbital-CI Schur Complement
    //   - Small active spaces (ndet <= ci_dense_limit): exact dense RelaxedCISchur
    //   - Large NativeCSF active spaces (ncsf <= ci_csf_limit): exact matrix-free CsfRelaxedCISchur
    // Scale-invariant & size-invariant basin-lock guard: wait for at least 2 exact upstream
    // AugHess steps AND small gradient + small max elementwise rotation angle (independent of
    // molecule size N_rot!) + small unclamped step norm + small |dE| before switching from
    // upstream AugHess to coupled Schur / TrustRegionAugHess.
    if (want_auto_opt && prev_step_used_schur) {
      if (gradient >= 0.85 * prev_schur_grad) {
        ++schur_stall_count;
      } else {
        schur_stall_count = 0;
      }
      const double avg_orb_macro_now = orb_macro_count > 0 ? (orb_macro_time_sum / orb_macro_count) : 0.0;
      const bool slow_without_drop = prev_step_used_csf_schur && avg_orb_macro_now > 0.0 &&
          (prev_schur_macro_sec > 5.0 * avg_orb_macro_now) && (gradient > 0.25 * prev_schur_grad);
      if (schur_stall_count >= 2 || slow_without_drop) {
        auto_schur_disabled = true;
        if (mpi__->rank() == 0 && do_prof) {
          muffle_->unmute();
          cout << "    * CASOPT auto disabling coupled Schur (stalls=" << schur_stall_count
               << ", slow=" << (slow_without_drop ? 1 : 0)
               << ", grad=" << scientific << setprecision(2) << gradient
               << "); finishing with exact orbital AugHess" << endl;
          muffle_->mute();
        }
      }
    }
    if (!prev_step_used_schur && prev_ah_valid && prev_orb_grad > 0.0) {
      const double r_raw = (prev_orb_grad > 1.0e-30) ? (gradient / prev_orb_grad) : 0.95;
      const double r_clamped = min(0.95, max(0.10, r_raw));
      orb_rho2 = orb_rho1;
      orb_rho1 = r_clamped;
    }
    prev_grad_valid = true;
    prev_grad_rms = gradient;

    // Scale-invariant basin-lock guard: relies strictly on size-invariant RMS gradient,
    // max elementwise rotation angle (< 0.08 rad), unclamped RFO lambda, and |dE|
    // (removed size-dependent Euclidean ||step||_2 < 0.25 which scaled as sqrt(N_rot)!).
    const double prev_dE = prev_ah_valid ? fabs(energy_av() - prev_ah_energy) : 1.0e9;
    if (!basin_locked && iter >= 2 && prev_ah_valid &&
        gradient < casopt_cfg.ci_schur_grad_thresh &&
        prev_ah_step_max < 0.08 &&
        prev_ah_lambda <= 1.0 + 1.0e-9 &&
        prev_dE < 5.0e-3) {
      basin_locked = true;
      tr_radius = min(casopt_cfg.trust_radius, max(0.25, 1.5 * prev_ah_step_norm));
    }
    // The automatic Schur candidate needs determinant coefficients and CSR.
    const bool try_coupled_schur = !tiled_ci && fci_exact_this_iter &&
        (want_relaxed_ah || (want_auto_opt && basin_locked && !auto_schur_disabled));
    // Only skip CsfRelaxedCISchur at the very end when 1 orbital step is already about to finish
    // (avoid blocking linear-creep tails like 0.57x/macro at 5e-9..1e-10 where 1 quadratic Schur step
    // replaces 5-9 uncoupled macros and converges tightly to ~1e-12!).
    const bool allow_csf_schur_here = want_relaxed_ah ||
        (gradient >= 2.0 * thresh_) || (orb_rho1 > 0.65 && gradient > thresh_);
    casopt::RelaxedCISchur ci_schur;
    casopt::CsfRelaxedCISchur csf_ci_schur;
    bool use_ci_schur = false;
    bool use_csf_ci_schur = false;
    if (try_coupled_schur) {
      // Contraction-rate online cost model for CsfRelaxedCISchur in "auto" mode:
      // Compares estimated remaining linear orbital macros N_orb (using deceleration-aware
      // contraction ratio rho = clamp(max(rho1, sqrt(rho1*rho2)), 0.10, 0.95)) against exact
      // quadratic Schur steps n_schur in [1, 3] (assuming g_{k+1} ~ 10 * g_k^2) using actual
      // measured multi-lane NativeCSF sigma wall time.
      auto eval_csf_schur_cost_ok = [&](const double sigma_sec) -> bool {
        if (!want_auto_opt || want_relaxed_ah || orb_macro_count <= 0 || orb_micro_count <= 0)
          return true;
        const double avg_orb_macro = orb_macro_time_sum / static_cast<double>(orb_macro_count);
        const double avg_orb_micro = orb_micro_time_sum / static_cast<double>(orb_micro_count);
        if (!(avg_orb_macro > 0.0)) return true;
        double rho_eff = 0.70;
        if (orb_rho1 > 0.0 && orb_rho2 > 0.0) {
          rho_eff = min(0.95, max(0.10, max(orb_rho1, sqrt(orb_rho1 * orb_rho2))));
        } else if (orb_rho1 > 0.0) {
          rho_eff = min(0.95, max(0.10, orb_rho1));
        }
        double n_orb_est = 1.0;
        if (gradient > thresh_ && thresh_ > 0.0) {
          const double raw_n = ceil(log(thresh_ / gradient) / log(rho_eff));
          n_orb_est = min(35.0, max(1.0, raw_n));
        }
        double n_schur_est = 3.0;
        if (gradient > thresh_ && thresh_ > 0.0) {
          double g_sim = gradient;
          int k_q = 0;
          while (g_sim > thresh_ && k_q < 3) {
            g_sim = 10.0 * g_sim * g_sim;
            ++k_q;
          }
          n_schur_est = static_cast<double>(max(1, k_q));
        }
        const double est_micros = (n_schur_est <= 1.0) ? 6.0 : 10.0;
        const double est_schur_macro = est_micros * (avg_orb_micro + 6.0 * sigma_sec) + last_fci_rdm_sec;
        const bool ok = (n_schur_est * est_schur_macro < n_orb_est * avg_orb_macro);
        if (!ok && mpi__->rank() == 0 && do_prof) {
          cout << "    * CASOPT auto skipped CsfRelaxedCISchur (" << static_cast<int>(n_schur_est)
               << "*est_schur=" << fixed << setprecision(3) << (n_schur_est * est_schur_macro)
               << "s >= N_orb(" << static_cast<int>(n_orb_est) << ", rho=" << setprecision(2) << rho_eff
               << ")*orb_macro=" << setprecision(3) << (n_orb_est * avg_orb_macro)
               << "s, sigma=" << sigma_sec << "s)" << endl;
        }
        return ok;
      };
      const double tci0 = do_prof ? casopt::now_sec() : 0.0;
      if (do_prof) muffle_->unmute();
      // A small determinant count used to force a CPU eigensolve and
      // download both half transformations, even with resident CSF roots.
      // Prefer the corresponding spin-adapted GPU response in that case.
      const bool small_device_ci = gpu::active_ci() && fci_->det() &&
          fci_->det()->size()<=static_cast<size_t>(casopt_cfg.ci_dense_limit);
      if (small_device_ci && csf_ci_schur.build(fci_, geom_, idata_, nstate_, casopt_cfg,
                                                  /*device_only=*/true)) {
        use_csf_ci_schur = true;
      } else if (ci_schur.build(fci_, geom_, nstate_, casopt_cfg)) {
        macro_cache.build_pair_caches(*geom_, *coeff_, packed_df.ready ? &packed_df : nullptr, true);
        macro_cache.build_ci_coupling_factors();
        use_ci_schur = true;
      } else if (allow_csf_schur_here) {
        const double pre_sigma_sec = fci_->last_csf_sigma_sec();
        const bool pre_cost_ok = (pre_sigma_sec > 0.0) ? eval_csf_schur_cost_ok(pre_sigma_sec) : true;
        if (pre_cost_ok && csf_ci_schur.build(fci_, geom_, idata_, nstate_, casopt_cfg)) {
          use_csf_ci_schur = (pre_sigma_sec > 0.0) ? true : eval_csf_schur_cost_ok(csf_ci_schur.last_sigma_sec);
        }
      }
      if (use_csf_ci_schur) {
        macro_cache.build_pair_caches(*geom_, *coeff_, packed_df.ready ? &packed_df : nullptr, true);
        csf_ci_schur.build_coupling(macro_cache);
      }
      if (do_prof) muffle_->mute();
      if (do_prof) casopt_prof.metric_prep += casopt::now_sec() - tci0;
    }
    const bool any_ci_schur = use_ci_schur || use_csf_ci_schur;

    const double grad_norm = gpu::active_ci() ? gradient*std::sqrt(double(grad->size())) : grad->norm();
    if (!thc_latched_exact && thc_k.ready) {
      const bool tail_hit = casopt_cfg.exact_final && (grad_norm < 2.0e-3 || gradient < max(50.0 * thresh_, 1.0e-5));
      const bool reject_hit = (thc_consec_rejects >= 2) || (thc_total_rejects >= 4 && grad_norm < 5.0e-2);
      if (tail_hit || reject_hit) {
        thc_latched_exact = true;
        if (mpi__->rank() == 0 && do_prof) {
          muffle_->unmute();
          cout << "    * CASOPT switching permanently from AO-THC-K to exact df_projected for quadratic endgame"
               << " (grad_rms=" << scientific << setprecision(2) << gradient
               << ", grad_norm=" << grad_norm << ", rejects=" << thc_total_rejects << ")" << endl;
          muffle_->mute();
        }
      }
    }
    const bool use_thc_hess_eff = use_macro_cache && thc_k.ready && !force_exact_ah_this_step && !thc_latched_exact;
    const bool use_fast_hess_eff = use_thc_hess_eff || use_fast_hess ||
        (use_macro_cache && (force_exact_ah_this_step || (thc_k.ready && !use_thc_hess_eff)));
    if (use_thc_hess_eff) {
      const double tm1 = do_prof ? casopt::now_sec() : 0.0;
      thc_k.prepare_macro(*coeff_, nclosed_, nact_);
      macro_cache.ensure_s_qpp(*geom_, casopt_cfg, packed_df.ready ? &packed_df : nullptr);
      if (do_prof) casopt_prof.metric_prep += casopt::now_sec() - tm1;
    } else if (use_fast_hess_eff) {
      const double tm1 = do_prof ? casopt::now_sec() : 0.0;
      macro_cache.build_pair_caches(*geom_, *coeff_, packed_df.ready ? &packed_df : nullptr);
      if (!packed_df.device) macro_cache.ensure_s_qpp(*geom_, casopt_cfg, packed_df.ready ? &packed_df : nullptr);
      if (do_prof) casopt_prof.metric_prep += casopt::now_sec() - tm1;
    } else {
      if (!half && nclosed_) {
        const double tm1 = do_prof ? casopt::now_sec() : 0.0;
        half = half_1j->apply_J();
        if (do_prof) casopt_prof.metric_prep += casopt::now_sec() - tm1;
      }
      if (!halfa) {
        const double tm1 = do_prof ? casopt::now_sec() : 0.0;
        halfa = fci_->jop()->mo2e_1ext()->apply_JJ();
        if (do_prof) casopt_prof.metric_prep += casopt::now_sec() - tm1;
      }
    }

    // Online symmetry check for SymmetricAOTHCK on macro 0
    if (use_thc_hess_eff && casopt_cfg.thc_check_symmetry && !thc_sym_checked) {
      thc_sym_checked = true;
      auto k1 = grad->copy();
      k1->normalize();
      auto k2 = apply_denom(grad, denom, 0.05, 1.0);
      k2->normalize();
      auto eval_thc = [&](const shared_ptr<const RotFile>& tv) {
        return macro_cache.eval_hess_trial_common(
            tv, *coeff_, cfock, afock, qxr_mat, true,
            [&](const Matrix& Tc, const Matrix& Ta_g, Matrix& Yc, Matrix& Ya) {
              thc_k.add_thc_projected_K(Tc, Ta_g, Yc, Ya, nullptr);
            }, nullptr);
      };
      auto s1 = eval_thc(k1);
      auto s2 = eval_thc(k2);
      const double d12 = k1->dot_product(*s2);
      const double d21 = k2->dot_product(*s1);
      const double rel = fabs(d12 - d21) / max(1.0, max(fabs(d12), fabs(d21)));
      if (mpi__->rank() == 0 && (do_prof || rel > casopt_cfg.thc_symmetry_tol)) {
        muffle_->unmute();
        cout << "    * CASOPT SymmetricAOTHCK symmetry check: k1^T H k2=" << scientific << setprecision(6)
             << d12 << ", rel_err=" << setprecision(2) << rel << endl;
        muffle_->mute();
      }
      if (rel > casopt_cfg.thc_symmetry_tol) {
        throw runtime_error("CASOPT SymmetricAOTHCK failed symmetry check!");
      }
    }

    // Optional bilinear symmetry audit for RelaxedCISchur / CsfRelaxedCISchur on first active macro iteration when profiling
    if (any_ci_schur && do_prof && !ci_sym_checked) {
      ci_sym_checked = true;
      auto k1 = grad->copy();
      k1->normalize();
      auto k2 = apply_denom(grad, denom, 0.05, 1.0);
      k2->normalize();
      auto s1 = k1->clone();
      auto s2 = k2->clone();
      if (use_ci_schur) {
        ci_schur.add_ci_schur_to_sigma(*k1, *coeff_, *cfock, macro_cache, u_nat, *s1);
        ci_schur.add_ci_schur_to_sigma(*k2, *coeff_, *cfock, macro_cache, u_nat, *s2);
      } else {
        csf_ci_schur.add_ci_schur_to_sigma(*k1, *coeff_, *cfock, macro_cache, u_nat, *s1);
        csf_ci_schur.add_ci_schur_to_sigma(*k2, *coeff_, *cfock, macro_cache, u_nat, *s2);
      }
      const double d12 = k1->dot_product(*s2);
      const double d21 = k2->dot_product(*s1);
      const double rel = fabs(d12 - d21) / max(1.0, max(fabs(d12), fabs(d21)));
      muffle_->unmute();
      if (mpi__->rank() == 0) {
        if (use_ci_schur) {
          cout << "    * CASOPT RelaxedCISchur active (ndet=" << ci_schur.ndet
               << ", nvalid=" << ci_schur.nvalid
               << ", k1^T dH k2=" << scientific << setprecision(6) << d12
               << ", sym_rel_err=" << setprecision(2) << rel << ")" << endl;
        } else {
          cout << "    * CASOPT CsfRelaxedCISchur active (ncsf=" << csf_ci_schur.ncsf
               << ", states=" << csf_ci_schur.nstate
               << ", k1^T dH k2=" << scientific << setprecision(6) << d12
               << ", sym_rel_err=" << setprecision(2) << rel << ")" << endl;
        }
      }
      muffle_->mute();
    }

    shared_ptr<const RotFile> sol;
    double final_lambda = 1.0;
    double final_dm = 0.0;
    bool final_use_tr_ah = false;

    for (int solve_pass = 0; solve_pass < 2; ++solve_pass) {
      const bool any_ci_schur_pass = use_ci_schur || use_csf_ci_schur;
      const bool use_tr_ah = casopt_cfg.enabled &&
          (any_ci_schur_pass || use_thc_hess_eff || force_exact_ah_this_step ||
           (casopt_cfg.adaptive_micro && basin_locked));
      const int eff_micro_budget = use_tr_ah
          ? adapt_ctrl.compute_budget(casopt_cfg, gradient, max_micro_iter_, tr_shrunk_recently)
          : max_micro_iter_;
      unique_ptr<casopt::TrustRegionAugHess> tr_solver;
      unique_ptr<gpu::CasCITrust> tr_gpu;
      unique_ptr<AugHess<RotFile>> native_solver;
      auto* device=packed_df.device.get();
      const bool resident_ah=device && use_fast_hess_eff && !use_tr_ah && !use_thc_hess_eff &&
          !any_ci_schur_pass && coeff_->mdim()==nocc_+nvirt_ &&
          device->begin_micro(nvirt_,eff_micro_budget,grad->data(),denom->data());
#ifdef BAGEL_CUDA
      if (use_tr_ah && gpu::active_ci() && device && use_fast_hess_eff && !use_thc_hess_eff)
        tr_gpu=gpu::make_ci_tr(grad->size(),eff_micro_budget,tr_radius,grad->data(),denom->data(),
            [](int m,double* vectors,double* values) {
              const int length=6*gpu::CasCITrust::small_order;
              double work[length];
              int info=0;
              ::dsyev_("V","L",&m,vectors,&m,values,work,&length,&info);
              return !info;
            });
      if (tr_gpu) tr_gpu->fast_preconditioner=device->fast_preconditioner();
#endif
      if (use_tr_ah && !tr_gpu)
        tr_solver.reset(new casopt::TrustRegionAugHess(max_micro_iter_, grad, tr_radius));
      else if (!use_tr_ah && !resident_ah)
        native_solver.reset(new AugHess<RotFile>(max_micro_iter_, grad));
      // Check dimensions and reserve scratch before committing to device-only
      // Krylov vectors. CPU Schur and unsupported products still use RotFile.
      const bool resident_tr = tr_gpu && !use_ci_schur && (!use_csf_ci_schur || csf_ci_schur.device) &&
          macro_cache.supports_device_hessian(*coeff_,*cfock,*afock,*qxr_mat) &&
          device->reserve_hessian(nvirt_);
      shared_ptr<RotFile> trot;
      if (tr_gpu) {
        if (!resident_tr) trot=grad->clone();
        if (!tr_gpu->next(.001,1.,resident_tr ? nullptr : trot->data()))
          throw runtime_error("Could not initialize CUDA trust-region subspace");
      } else if (!resident_ah) {
        trot = apply_denom(grad, denom, 0.001, 1.0);
        trot->normalize();
      }

      bool schur_aborted = false;
      bool schur_indefinite = false;
      int tr_device_steps = 0;
      double tr_min = 0.;
      double step_lambda = 1.0;

      for (int miter = 0; miter != eff_micro_budget; ++miter) {
        Timer mtimer;
        const double tmic0 = casopt::now_sec();
        if (do_prof) ++casopt_prof.n_micro;
        shared_ptr<RotFile> sigma;
        if (resident_ah) {
          device->micro_product(nvirt_,coeff_->data(),cfock->data(),afock->data(),qxr_mat->data());
        } else if (resident_tr) {
          device->device_product(nvirt_,coeff_->data(),cfock->data(),afock->data(),qxr_mat->data(),
                                 tr_gpu->trial_device(),tr_gpu->image_device());
        } else if (use_thc_hess_eff) {
          sigma = macro_cache.eval_hess_trial_common(
              trot, *coeff_, cfock, afock, qxr_mat,
              /*include_G_terms=*/true,
              [&](const Matrix& Tc, const Matrix& Ta_g, Matrix& Yc, Matrix& Ya) {
                thc_k.add_thc_projected_K(Tc, Ta_g, Yc, Ya, do_prof ? &casopt_prof : nullptr);
              },
              do_prof ? &casopt_prof : nullptr);
        } else if (use_fast_hess_eff) {
          sigma = macro_cache.eval_hess_trial_common(
              trot, *coeff_, cfock, afock, qxr_mat,
              /*include_G_terms=*/true,
              [&](const Matrix& Tc, const Matrix& Ta_g, Matrix& Yc, Matrix& Ya) {
                macro_cache.add_exact_projected_K(*geom_->df(), casopt_cfg,
                                                  packed_df.ready ? &packed_df : nullptr,
                                                  Tc, Ta_g, Yc, Ya,
                                                  do_prof ? &casopt_prof : nullptr);
              },
              do_prof ? &casopt_prof : nullptr, packed_df.device.get());
        } else {
          sigma = compute_hess_trial(trot, half, halfa, cfock, afock, qxr_mat);
        }
        // Wall time for the orbital HVP call, excluding CI Schur and AH.
        // Do not synchronize a resident CUDA solve for instrumentation.
        if (do_prof) casopt_prof.micro_hvp += casopt::now_sec() - tmic0;
        if (!any_ci_schur_pass && iter >= 1) {
          orb_micro_time_sum += casopt::now_sec() - tmic0;
          ++orb_micro_count;
        }
        if (use_ci_schur) {
          ci_schur.add_ci_schur_to_sigma(*trot, *coeff_, *cfock, macro_cache, u_nat, *sigma);
        } else if (use_csf_ci_schur) {
          const bool applied = resident_tr
              ? csf_ci_schur.add_gpu_schur(tr_gpu->trial_device(),*coeff_,*cfock,u_nat,tr_gpu->image_device(),true)
              : csf_ci_schur.add_ci_schur_to_sigma(*trot, *coeff_, *cfock, macro_cache, u_nat, *sigma);
          if (!applied) {
            schur_aborted = true;
            break;
          }
        }
        const double tmic1 = do_prof ? casopt::now_sec() : 0.0;
        shared_ptr<RotFile> residual;
        double lambda, epsilon, stepsize;
        double err;
        if (resident_ah) {
          err=device->micro_residual(lambda,epsilon,stepsize);
        } else if (tr_gpu) {
          err=tr_gpu->residual(resident_tr ? nullptr : sigma->data(),lambda,epsilon,stepsize);
          ++tr_device_steps;
        } else {
          tie(residual, lambda, epsilon, stepsize) = use_tr_ah
              ? tr_solver->compute_residual(trot, sigma)
              : native_solver->compute_residual(trot, sigma);
          err=residual->norm()/lambda;
        }
        if (do_prof) {
          const double tmic2 = casopt::now_sec();
          casopt_prof.micro_aughess += tmic2 - tmic1;
          casopt_prof.micro_total += tmic2 - tmic0;
        }
        step_lambda = lambda;
        // Cauchy-interlacing saddle-escape guard in "auto" mode:
        // If Q^T H_relaxed Q has a negative eigenvalue (< -1e-6), then lambda_min(H_relaxed) < -1e-6
        // is guaranteed (zero false positives at any strict local minimum where H_relaxed > 0!).
        // Abort coupled Schur and cleanly fall back to exact pure-H_oo AugHess so "auto" mode
        // never escapes an upstream stationary basin into a different active-space local minimum.
        if (use_tr_ah) tr_min=tr_gpu ? tr_gpu->last_min_eig() : tr_solver->last_min_eig();
        if (want_auto_opt && any_ci_schur_pass && use_tr_ah && tr_min < -1.0e-6) {
          schur_aborted = true;
          schur_indefinite = true;
          break;
        }
        muffle_->unmute();
        if (!miter) cout << endl;
        cout << "         res : " << setw(8) << setprecision(2) << scientific << err
             <<       "   lamb: " << setw(8) << setprecision(2) << scientific << lambda
             <<       "   eps : " << setw(8) << setprecision(2) << scientific << epsilon
             <<       "   step: " << setw(8) << setprecision(2) << scientific << stepsize
             << setw(8) << fixed << setprecision(2) << mtimer.tick() << endl;
        muffle_->mute();
        const double stop_tol = use_tr_ah
            ? adapt_ctrl.compute_tol(casopt_cfg, grad_norm, gradient, thresh_micro_, thresh_microstep_, stepsize, tr_radius, miter)
            : max(thresh_micro_, stepsize * thresh_microstep_);
        if (err < stop_tol)
          break;

        if (resident_ah) {
          if (!device->next_micro(-epsilon,1./lambda)) break;
          continue;
        }
        if (tr_gpu) {
          if (!tr_gpu->next(-epsilon,1./lambda,resident_tr ? nullptr : trot->data())) break;
          continue;
        }
        trot = apply_denom(residual, denom, -epsilon, 1.0 / lambda);
        double nrm = 0.0;
        for (int i = 0; i != 10; ++i) {
          nrm = use_tr_ah ? tr_solver->orthog(trot) : native_solver->orthog(trot);
          if (nrm > 0.25) break;
        }
        if (nrm < 1.0e-12) break;
      }

      if (tr_gpu && do_prof) {
        muffle_->unmute();
        cout << "  CUDA_CI_TR steps=" << tr_device_steps << " rotations=" << grad->size()
             << " resident=" << int(resident_tr) << " host_projected=" << tr_gpu->host_projections
             << " fp32_seed=" << tr_gpu->fast_preconditioner << endl;
        muffle_->mute();
      }
      if (schur_aborted && solve_pass == 0) {
        use_ci_schur = false;
        use_csf_ci_schur = false;
        if (schur_indefinite && want_auto_opt) {
          if (extrapolate) orbital.negative_curvature(energy_av());
          ++auto_schur_indef_count;
          basin_locked = false;
          if (auto_schur_indef_count >= 2 || gradient < 1.0e-4)
            auto_schur_disabled = true;
          if (mpi__->rank() == 0 && do_prof) {
            muffle_->unmute();
            cout << "    * CASOPT auto coupled Schur detected indefinite curvature (min_eig="
                 << scientific << setprecision(2) << tr_min
                 << "); falling back to exact orbital AugHess to preserve upstream basin" << endl;
            muffle_->mute();
          }
        }
        continue;
      }

      if (tr_gpu) {
        auto step=grad->clone();
        final_dm=tr_gpu->finish(step->data());
        sol=step;
      } else if (resident_ah) {
        auto step=grad->clone();
        device->end_micro(step->data());
        sol=step;
      } else sol = use_tr_ah ? tr_solver->civec() : native_solver->civec();
      final_lambda = step_lambda;
      final_use_tr_ah = use_tr_ah;
      if (tr_solver) final_dm=tr_solver->model_reduction();
      break;
    }

    const double tupd0 = do_prof ? casopt::now_sec() : 0.0;
    if (extrapolate && !orbital.disabled && final_use_tr_ah && basin_locked &&
        !use_ci_schur && !use_csf_ci_schur && fci_exact_this_iter &&
        !tr_shrunk_recently && final_lambda <= 1. + 1.e-9 && gradient < 1.e-4) {
      auto transport = [&](RotFile& x) {
        casopt::transport_rotfile_natorb(x,nclosed_,nact_,nvirt_,u_nat);
      };
      const int span = orbital.advance(transport,*grad,gradient,thresh_,energy_av(),tr_radius,sol,final_dm);
      if (span > 1 && do_prof && mpi__->rank() == 0) {
        muffle_->unmute();
        cout << "  CASOPT_ORBITAL_EXTRAPOLATION macro=" << iter << " span=" << span
             << " scale=" << scientific << setprecision(6) << orbital.applied << endl;
        muffle_->mute();
      }
    } else orbital.reset();
    double step_norm_now=0.,step_max_now=0.;
    if (auto* ci=gpu::active_ci())
      ci->step_stats(sol->size(),sol->data(),step_norm_now,step_max_now);
    else {
      step_norm_now=sol->norm();
      for (int i=0;i<sol->size();++i)
        step_max_now=std::max(step_max_now,std::abs(sol->data(i)));
    }
    prev_ah_valid = true;
    prev_ah_energy = energy_av();
    prev_ah_step_norm = step_norm_now;
    prev_ah_step_max = step_max_now;
    prev_ah_lambda = final_lambda;
    adapt_ctrl.record(grad_norm);
    if (final_use_tr_ah) {
      tr_prev_coeff = make_shared<Coeff>(tiled_ci ? *ci_orbitals : *coeff_);
      tr_prev_ci_guess = fci_->next_guess();
      tr_prev_energies = energy_;
      tr_prev_energy = energy_av();
      tr_prev_dm = final_dm;
      tr_prev_step_norm = step_norm_now;
      tr_has_prev = true;
    }
    if (packed_df.device) {
      auto updated = make_shared<Coeff>(*coeff_);
      if (coeff_->mdim() == nocc_+nvirt_ &&
          packed_df.device->orbital_update(nvirt_, coeff_->data(), sol->data(), step_norm_now, updated->data()))
        coeff_ = updated;
      else
        coeff_ = make_shared<Coeff>(casopt::apply_orbital_rotation(*coeff_, *sol, nclosed_, nact_, nvirt_));
    } else
      coeff_ = make_shared<Coeff>(*coeff_ * casopt::rotfile_exp_matrix(*sol));
    if (tiled_ci) {
      // Undo only the within-active natural rotation. This transports
      // the old root guess without a full determinant representation.
      auto next=make_shared<Coeff>(*coeff_);
      next->copy_block(0,nclosed_,coeff_->ndim(),nact_,coeff_->slice(nclosed_,nocc_) ^ u_nat);
      coeff_=next;
    }
    if (do_prof) casopt_prof.orbital_update += casopt::now_sec() - tupd0;

    const double macro_wall_sec = casopt::now_sec() - t_macro_wall0;
    if (do_prof && use_csf_ci_schur) {
      casopt_prof.schur_build_sigmas += csf_ci_schur.total_build_sigma_calls;
      casopt_prof.schur_cg_sigmas += csf_ci_schur.total_cg_sigma_calls;
    }
    const bool used_schur_now = use_ci_schur || use_csf_ci_schur;
    prev_step_used_schur = used_schur_now;
    prev_step_used_csf_schur = use_csf_ci_schur;
    if (used_schur_now) {
      prev_schur_grad = gradient;
      prev_schur_macro_sec = macro_wall_sec;
      prev_orb_grad = -1.0;
    } else {
      prev_orb_grad = gradient;
      if (iter >= 1) {
        orb_macro_time_sum += macro_wall_sec;
        ++orb_macro_count;
      }
    }

#ifndef DISABLE_SERIALIZATION
    if (restart_cas_) {
      stringstream ss; ss << "casscf_" << iter;
      OArchive archive(ss.str());
      auto ref = make_shared<const Reference>(geom_, coeff_, nclosed_, nact_, nvirt_, energy_);
      archive << ref;
    }
#endif
  }
  }
  if (fci_) fci_->set_thresh(base_fci_thresh);
  if (max_iter_ > 0 && !converged) {
    if (tiled_ci || (external_rdm_.empty() && !conv_ignore_)) {
      throw runtime_error("Max iteration reached during the second-order optimization.");
    } else {
      if (!print_ci_all_iters && fci_ && external_rdm_.empty()) fci_->print_ci();
      muffle_->unmute();
      cout << endl << "    * Max iteration reached during the second-order optimization.  Convergence not reached! *   " << endl << endl;
    }
  }
  muffle_->unmute();
  if (casopt_cfg.enabled && casopt_cfg.profile) {
    casopt_prof.macro_total = casopt::now_sec() - t_cas_all0;
  }

  // block diagonalize coeff_ in nclosed and nvirt
  const double t_semi0 = (casopt_cfg.enabled && casopt_cfg.profile) ? casopt::now_sec() : 0.0;
  if (max_iter_ > 0) {
    shared_ptr<Matrix> active_trans;
    if (final_core && final_active) {
      auto result=make_shared<Coeff>(*coeff_);
      if (canonical_) active_trans=make_shared<Matrix>(nact_,nact_);
      eig_=VectorB(nmo_);
      occup_=VectorB(nmo_);
      gpu::active_ci()->semicanonical(coeff_->ndim(),nclosed_,nvirt_,coeff_->data(),
          final_core->data(),final_active->data(),fci_->rdm1_av()->data(),result->data(),
          eig_.data(),occup_.data(),active_trans ? active_trans->data() : nullptr);
      coeff_=result;
    } else {
      auto tmp = semi_canonical_orb(&active_trans);
      coeff_ = get<0>(tmp);
      eig_   = get<1>(tmp);
      occup_ = get<2>(tmp);
    }
    if (active_trans && nact_ && external_rdm_.empty()) {
      fci_->rotate_next_guess(active_trans);
    }
  }

  // this is not needed for energy, but for consistency we want to have this...
  // update construct Jop from scratch
  if (nact_ && external_rdm_.empty() && !tiled_ci) {
    fci_->update(coeff_);
    // A3 exact post-semicanonical Givens CI transport verification:
    // verifies orthonormality + 1 exact H'*C audit + ordering + energy invariance,
    // skipping redundant Davidson when all checks pass (seamless fallback otherwise).
    const bool direct_ok = converged && casopt_cfg.enabled &&
                           fci_->try_accept_rotated_roots(energy_, energy_av());
    if (!direct_ok) {
      fci_->compute();
    }
    if (casopt_cfg.enabled && casopt_cfg.profile) {
      casopt_prof.semicanon_direct_hit = direct_ok ? 1 : 0;
      casopt_prof.semicanon_sigmas += fci_->last_fci_davidson_sigma_calls() + fci_->last_fci_audit_sigma_calls();
    }
    fci_->compute_rdm12();
  }
  if (auto* namd_ctx = ::bagel::namd::active_context()) {
    std::vector<::bagel::namd::BfgsWarmStartPair> bfgs_out;
    bfgs_out.reserve(sosci_state.history.size());
    for (const auto& p : sosci_state.history) {
      ::bagel::namd::BfgsWarmStartPair bp;
      bp.s = p.s;
      bp.y = p.y;
      bp.rho = p.rho;
      bfgs_out.push_back(std::move(bp));
    }
    namd_ctx->record_casscf_converged(
        geom_, coeff_, (nact_ && fci_ && external_rdm_.empty()) ? fci_->conv_to_ciwfn() : nullptr,
        energy_, nclosed_, nact_, nvirt_, last_macro_iters, bfgs_out,
        want_sosci_lbfgs ? sosci_state.trust_radius : tr_radius);
  }
  if (casopt_cfg.enabled && casopt_cfg.profile && mpi__->rank() == 0) {
    casopt_prof.semicanon_total = casopt::now_sec() - t_semi0;
    casopt_prof.print(cout);
    ostringstream diagnostic;
    diagnostic << setprecision(17) << "  CAS_THRESH orbital=" << thresh_
               << " fci=" << base_fci_thresh << " fci_min=" << min_fci_thresh
               << " fci_max=" << max_fci_thresh << " micro=" << thresh_micro_
               << " microstep=" << thresh_microstep_;
    if (converged) {
      diagnostic << " orbital_rms=" << final_orbital_rms;
      if (fci_ && fci_->has_fci_max_rms()) diagnostic << " fci_rms=" << fci_->last_fci_max_rms();
      diagnostic << "\n  CAS_RESULT";
      for (double value : energy_) diagnostic << " " << value;
    }
    cout << diagnostic.str() << endl;
    if (packed_df.device && converged) {
      ostringstream out;
      out << "  CUDA_CASSCF energies" << setprecision(17);
      for (double value : energy_) out << " " << value;
      cout << out.str() << endl;
    }
  }

  // Explicitly release PackedWhitenedDF, CasMicroScratch & SymmetricAOTHCK before returning to CASPT2 / Z-CASSCF!
  if (packed_df.device && fci_ && fci_->jop() && fci_->jop()->mo2e_1ext())
    packed_df.device->materialize_raw(fci_->jop()->mo2e_1ext()->block(0)->data());
  if (auto* transfer=casopt::PT2Handoff::current()) {
    if (!converged) throw runtime_error("DF handoff requires a converged CASSCF");
    if (packed_df.device && packed_df.device->streamed()) packed_df.device.reset();
#ifdef BAGEL_CUDA
    if (packed_df.device && options.ozaki2) packed_df.device->begin_pt2();
#endif
    if (packed_df.ready) transfer->packed=std::move(packed_df);
  }
  packed_df.release();
  micro_scratch.release();
  thc_k.release();

  if (nstate_ == 1) {
    const MatView ocoeff = coeff_->slice(0, nocc_);
    Dipole dipole(geom_, make_shared<Matrix>(ocoeff * *fci_->rdm1(0)->rdm1_mat(nclosed_) ^ ocoeff));
    dipole.compute();
  }

  // calculate the HFCCs
  if (do_hyperfine_ && !geom_->external() && nstate_ == 1) {
    HyperFine hfcc(geom_, spin_density(), fci_->det()->nspin(), "CASSCF");
    hfcc.compute();
  }
}


shared_ptr<RotFile> CASSecond::apply_denom(shared_ptr<const RotFile> grad, shared_ptr<const RotFile> denom, const double shift, const double scale) const {
  shared_ptr<RotFile> out = grad->copy();
  for (int i = 0; i != out->size(); ++i)
    if (fabs(denom->data(i)*scale+shift) > 1.0e-12)
      out->data(i) /= denom->data(i)*scale+shift;
  return out;
}


shared_ptr<RotFile> CASSecond::compute_gradient(shared_ptr<const Matrix> cfock, shared_ptr<const Matrix> afock, shared_ptr<const Matrix> qxr) const {
  auto sigma = make_shared<RotFile>(nclosed_, nact_, nvirt_);
  shared_ptr<const RDM<1>> rdm1 = fci_->rdm1_av();
  if (nclosed_ && nvirt_) {
    double* target = sigma->ptr_vc();
    for (int i = 0; i != nclosed_; ++i, target += nvirt_) {
      blas::ax_plus_y_n(4.0, cfock->element_ptr(nocc_,i), nvirt_, target);
      blas::ax_plus_y_n(4.0, afock->element_ptr(nocc_,i), nvirt_, target);
    }
  }
  if (nvirt_) {
    double* target = sigma->ptr_va();
    for (int i = 0; i != nact_; ++i, target += nvirt_) {
      blas::ax_plus_y_n(2.0, qxr->element_ptr(nocc_, i), nvirt_, target);
      for (int j = 0; j != nact_; ++j)
        blas::ax_plus_y_n(2.0*rdm1->element(j,i), cfock->element_ptr(nocc_, nclosed_+j), nvirt_, target);
    }
  }
  if (nclosed_) {
    double* target = sigma->ptr_ca();
    for (int i = 0; i != nact_; ++i, target += nclosed_) {
      blas::ax_plus_y_n(4.0, cfock->element_ptr(0,nclosed_+i), nclosed_, target);
      blas::ax_plus_y_n(4.0, afock->element_ptr(0,nclosed_+i), nclosed_, target);
      blas::ax_plus_y_n(-2.0, qxr->element_ptr(0, i), nclosed_, target);
      for (int j = 0; j != nact_; ++j)
        blas::ax_plus_y_n(-2.0*rdm1->element(j,i), cfock->element_ptr(0,nclosed_+j), nclosed_, target);
    }
  }
  return sigma;
}


shared_ptr<RotFile> CASSecond::compute_denom(shared_ptr<const DFHalfDist> half, shared_ptr<const DFHalfDist> half_1j, shared_ptr<const DFHalfDist> halfa,
                                             shared_ptr<const Matrix> cfock, shared_ptr<const Matrix> afock) const {
  auto denom = make_shared<RotFile>(nclosed_, nact_, nvirt_);
  const MatView ccoeff = coeff_->slice(0, nclosed_);
  const MatView acoeff = coeff_->slice(nclosed_, nocc_);
  const MatView vcoeff = coeff_->slice(nocc_, nocc_+nvirt_);

  Matrix rdm1(nact_, nact_);
  copy_n(fci_->rdm1_av()->data(), nact_*nact_, rdm1.data());
  {
    const Matrix fcd = *cfock->get_submatrix(nclosed_, nclosed_, nact_, nact_) * rdm1;
    const Matrix fock = *cfock + *afock;
    for (int i = 0; i != nact_; ++i)
      for (int j = 0; j != nclosed_; ++j)
        denom->ele_ca(j, i) += 4.0 * fock(i+nclosed_, i+nclosed_) - 4.0 * fock(j, j) - 2.0 * fcd(i, i) + 2.0 * (*cfock)(j, j) * rdm1(i, i);
    for (int i = 0; i != nclosed_; ++i)
      for (int j = 0; j != nvirt_; ++j)
        denom->ele_vc(j, i) += 4.0 * fock(j+nocc_, j+nocc_) - 4.0 * fock(i, i);
    for (int i = 0; i != nact_; ++i)
      for (int j = 0; j != nvirt_; ++j)
        denom->ele_va(j, i) += 2.0 * (*cfock)(j+nocc_, j+nocc_) * rdm1(i, i) - 2.0 * fcd(i, i);

    const int nao = coeff_->ndim();
    if (nclosed_ && nvirt_) {
      auto vvc = half_1j->compute_second_transform(vcoeff)->form_4index_diagonal()->transpose();
      denom->ax_plus_y_vc(12.0, *vvc);

      shared_ptr<const DFFullDist> vgcc = half->compute_second_transform(ccoeff);
      const int nri = vgcc->block(0)->asize();
      Matrix tmp(nao, nao);
      for (int i = 0; i != nclosed_; ++i) {
        dgemv_("T", nri, nao*nao, 1.0, geom_->df()->block(0)->data(), nri, vgcc->block(0)->data()+nri*(i+nclosed_*i), 1, 0.0, tmp.data(), 1);
        if (!vgcc->serial())
          tmp.allreduce();
        Matrix tmp0 = vcoeff % tmp * vcoeff;
        blas::ax_plus_y_n(-4.0, tmp0.diag().data(), nvirt_, denom->ptr_vc()+nvirt_*i);
      }
    }
    shared_ptr<const DFFullDist> vaa  = halfa->compute_second_transform(acoeff);
    const int nri = vaa->block(0)->asize();
    {
      shared_ptr<const DFFullDist> vgaa = vaa->apply_2rdm(*fci_->rdm2_av());
      Matrix tmp(nao, nao);
      for (int i = 0; i != nact_; ++i) {
        dgemv_("T", nri, nao*nao, 1.0, geom_->df()->block(0)->data(), nri, vgaa->block(0)->data()+nri*(i+nact_*i), 1, 0.0, tmp.data(), 1);
        if (!vgaa->serial())
          tmp.allreduce();
        if (nvirt_) {
          Matrix tmp0 = vcoeff % tmp * vcoeff;
          blas::ax_plus_y_n(2.0, tmp0.diag().data(), nvirt_, denom->ptr_va()+nvirt_*i);
        }
        if (nclosed_) {
          Matrix tmp1 = ccoeff % tmp * ccoeff;
          blas::ax_plus_y_n(2.0, tmp1.diag().data(), nclosed_, denom->ptr_ca()+nclosed_*i);
        }
      }
      shared_ptr<const DFFullDist> vaa_noj = fci_->jop()->mo2e_1ext()->compute_second_transform(acoeff);
      shared_ptr<const Matrix> mo2e = vaa->form_4index(vaa_noj, 1.0);
      for (int i = 0; i != nact_; ++i) {
        const double e2 = -2.0 * blas::dot_product(mo2e->element_ptr(0, i*nact_), nact_*nact_*nact_, fci_->rdm2_av()->element_ptr(0,0,0,i));
        for (int j = 0; j != nvirt_; ++j)
          denom->ele_va(j, i) += e2;
        for (int j = 0; j != nclosed_; ++j)
          denom->ele_ca(j, i) += e2;
      }

      Matrix rdmk(nact_*nact_, nact_);
      for (int i = 0; i != nact_; ++i)
        for (int j = 0; j != nact_; ++j)
          for (int k = 0; k != nact_; ++k)
            rdmk(k+nact_*j, i) = fci_->rdm2_av()->element(k, i, j, i) + fci_->rdm2_av()->element(k, i, i, j);
      if (nvirt_) {
        shared_ptr<const DFFullDist> vav = fci_->jop()->mo2e_1ext()->compute_second_transform(vcoeff)->apply_J();
        denom->ax_plus_y_va(2.0, *(rdmk % *vav->form_4index_diagonal_part()).transpose());
      }
      if (nclosed_) {
        shared_ptr<const DFFullDist> vac = fci_->jop()->mo2e_1ext()->compute_second_transform(ccoeff)->apply_J();
        shared_ptr<const Matrix> mcaa = vac->form_4index_diagonal_part()->transpose();
        denom->ax_plus_y_ca(2.0, *mcaa * rdmk);
        shared_ptr<Matrix> mcaad = mcaa->copy();
        dgemm_("N", "N", nclosed_*nact_, nact_, nact_, -1.0, mcaa->data(), nclosed_*nact_, rdm1.data(), nact_, 1.0, mcaad->data(), nclosed_*nact_);
        for (int i = 0; i != nact_; ++i)
          blas::ax_plus_y_n(12.0, mcaad->element_ptr(0, i+nact_*i), nclosed_, denom->ptr_ca()+i*nclosed_);
      }
    }
    if (nclosed_) {
      Matrix tmp(nao, nao);
      shared_ptr<DFFullDist> vgaa = vaa->copy();
      vgaa = vgaa->transform_occ1(make_shared<Matrix>(rdm1));
      vgaa->ax_plus_y(-1.0, vaa);
      for (int i = 0; i != nact_; ++i) {
        dgemv_("T", nri, nao*nao, 1.0, geom_->df()->block(0)->data(), nri, vgaa->block(0)->data()+nri*(i+nact_*i), 1, 0.0, tmp.data(), 1);
        if (!vgaa->serial())
          tmp.allreduce();
        Matrix tmp0 = ccoeff % tmp * ccoeff;
        blas::ax_plus_y_n(4.0, tmp0.diag().data(), nclosed_, denom->ptr_ca()+nclosed_*i);
      }
    }
  }
  return denom;
}


shared_ptr<RotFile> CASSecond::compute_hess_trial(shared_ptr<const RotFile> trot, shared_ptr<const DFHalfDist> half, shared_ptr<const DFHalfDist> halfa,
                                                  shared_ptr<const Matrix> cfock, shared_ptr<const Matrix> afock, shared_ptr<const Matrix> qxr) const {
  shared_ptr<RotFile> sigma = trot->clone();
  if (!nclosed_ && !nvirt_) return sigma;

  shared_ptr<const Matrix> va = nvirt_ ? trot->va_mat() : nullptr;
  shared_ptr<const Matrix> ca = nclosed_ ? trot->ca_mat() : nullptr;
  shared_ptr<const Matrix> vc = nvirt_ && nclosed_ ? trot->vc_mat() : nullptr;

  shared_ptr<const Matrix> fcaa = cfock->get_submatrix(nclosed_, nclosed_, nact_, nact_);
  shared_ptr<const Matrix> faaa = afock->get_submatrix(nclosed_, nclosed_, nact_, nact_);
  shared_ptr<const Matrix> fcva = nvirt_ ? cfock->get_submatrix(nocc_, nclosed_, nvirt_, nact_) : nullptr;
  shared_ptr<const Matrix> fava = nvirt_ ? afock->get_submatrix(nocc_, nclosed_, nvirt_, nact_) : nullptr;
  shared_ptr<const Matrix> fcvv = nvirt_ ? cfock->get_submatrix(nocc_, nocc_, nvirt_, nvirt_) : nullptr;
  shared_ptr<const Matrix> favv = nvirt_ ? afock->get_submatrix(nocc_, nocc_, nvirt_, nvirt_) : nullptr;
  shared_ptr<const Matrix> fccc = nclosed_ ? cfock->get_submatrix(0, 0, nclosed_, nclosed_) : nullptr;
  shared_ptr<const Matrix> facc = nclosed_ ? afock->get_submatrix(0, 0, nclosed_, nclosed_) : nullptr;
  shared_ptr<const Matrix> fcca = nclosed_ ? cfock->get_submatrix(0, nclosed_, nclosed_, nact_) : nullptr;
  shared_ptr<const Matrix> faca = nclosed_ ? afock->get_submatrix(0, nclosed_, nclosed_, nact_) : nullptr;
  shared_ptr<const Matrix> fcvc = nvirt_ && nclosed_ ? cfock->get_submatrix(nocc_, 0, nvirt_, nclosed_) : nullptr;
  shared_ptr<const Matrix> favc = nvirt_ && nclosed_ ? afock->get_submatrix(nocc_, 0, nvirt_, nclosed_) : nullptr;

  const MatView ccoeff = coeff_->slice(0, nclosed_);
  const MatView acoeff = coeff_->slice(nclosed_, nocc_);
  const MatView vcoeff = coeff_->slice(nocc_, nocc_+nvirt_);

  Matrix rdm1(nact_, nact_);
  copy_n(fci_->rdm1_av()->data(), nact_*nact_, rdm1.data());

  // lambda for computing g(D)
  auto compute_gd = [&,this](shared_ptr<const DFHalfDist> halft, shared_ptr<const DFHalfDist> halfjj, const MatView pcoeff) {
    shared_ptr<const Matrix> pcoefft = make_shared<Matrix>(pcoeff)->transpose();
    shared_ptr<Matrix> gd = geom_->df()->compute_Jop(halft, pcoefft);
    shared_ptr<Matrix> ex0 = halfjj->form_2index(halft, 1.0);
    ex0->symmetrize();
    gd->ax_plus_y(-0.5, ex0);
    return gd;
  };

  // g(t_vc) operator and g(t_ac) operator
  if (nclosed_) {
    const Matrix tcoeff = nvirt_ ? vcoeff * *vc + acoeff * *ca->transpose() : acoeff * *ca->transpose();
    auto halft = geom_->df()->compute_half_transform(tcoeff);
    const Matrix gt = *compute_gd(halft, half, ccoeff);
    sigma->ax_plus_y_ca(32.0, ccoeff % gt * acoeff);
    if (nvirt_) {
      sigma->ax_plus_y_vc(32.0, vcoeff % gt * ccoeff);
      sigma->ax_plus_y_va(16.0, vcoeff % gt * acoeff * rdm1);
    }
    sigma->ax_plus_y_ca(-16.0, ccoeff % gt * acoeff * rdm1);
  }
  // g(t_va - t_ca)
  const Matrix tcoeff = [&]() {
    if (!nvirt_) return (ccoeff * *ca) * (-1.0);
    if (!nclosed_) return vcoeff * *va;
    return vcoeff * *va - ccoeff * *ca;
  }();
  shared_ptr<const DFHalfDist> halfta = geom_->df()->compute_half_transform(tcoeff);
  if (nclosed_) {
    shared_ptr<DFHalfDist> halftad = halfta->copy();
    halftad = halftad->transform_occ(make_shared<Matrix>(rdm1));
    const Matrix gt = *compute_gd(halftad, halfa, acoeff);
    sigma->ax_plus_y_ca(16.0, ccoeff % gt * acoeff);
    if (nvirt_) {
      sigma->ax_plus_y_vc(16.0, vcoeff % gt * ccoeff);
    }
  }
  // terms with Qvec
  {
    shared_ptr<const Matrix> qaa = qxr->cut(nclosed_, nocc_);
    if (nvirt_) {
      sigma->ax_plus_y_va(-2.0, *va ^ *qaa);
      sigma->ax_plus_y_va(-2.0, *va * *qaa);
    }
    if (nclosed_) {
      if (nvirt_) {
        shared_ptr<const Matrix> qva = qxr->cut(nocc_, nocc_+nvirt_);
        shared_ptr<const Matrix> qca = qxr->cut(0, nclosed_);
        sigma->ax_plus_y_vc(-2.0, *va ^ *qca);
        sigma->ax_plus_y_va(-2.0, *vc * *qca);
        sigma->ax_plus_y_ca(-2.0, *vc % *qva);
        sigma->ax_plus_y_vc(-2.0, *qva ^ *ca);
      }
      sigma->ax_plus_y_ca(-2.0, *ca ^ *qaa);
      sigma->ax_plus_y_ca(-2.0, *ca * *qaa);
    }
  }
  // compute Q' and Q''
  {
    shared_ptr<const DFFullDist> fullaa = halfa->compute_second_transform(acoeff);
    shared_ptr<DFFullDist> fullta = halfta->compute_second_transform(acoeff);
    shared_ptr<const DFFullDist> fulltas = fullta->swap();
    fullta->ax_plus_y(1.0, fulltas);
    shared_ptr<const DFFullDist> fullaaD = fullaa->apply_2rdm(*fci_->rdm2_av());
    shared_ptr<const DFFullDist> fulltaD = fullta->apply_2rdm(*fci_->rdm2_av());
    shared_ptr<const Matrix> qp  = halfa->form_2index(fulltaD, 1.0);
    shared_ptr<const Matrix> qpp = halfta->form_2index(fullaaD, 1.0);

    if (nvirt_) {
      sigma->ax_plus_y_va( 4.0, vcoeff % (*qp + *qpp));
    }
    if (nclosed_)
      sigma->ax_plus_y_ca(-4.0, ccoeff % (*qp + *qpp));
  }

  // next 1-electron contribution...
  {
    if (nvirt_) {
      sigma->ax_plus_y_va( 4.0, *fcvv * *va * rdm1);
      sigma->ax_plus_y_va(-2.0, *va * (rdm1 * *fcaa + *fcaa * rdm1));
    }
    if (nclosed_) {
      sigma->ax_plus_y_ca( 8.0, *ca * (*fcaa + *faaa));
      if (nvirt_) {
        sigma->ax_plus_y_ca( 8.0, *vc % (*fcva + *fava));
        sigma->ax_plus_y_vc(-8.0, *vc * (*fccc + *facc));
        sigma->ax_plus_y_va(-4.0, *vc * (*fcca + *faca));
        sigma->ax_plus_y_vc(-4.0, *va ^ (*fcca + *faca));
      }
      sigma->ax_plus_y_ca(-2.0, *ca * (rdm1 * *fcaa + *fcaa * rdm1));
      if (nvirt_) {
        sigma->ax_plus_y_vc( 8.0, (*fcvv + *favv) * *vc);
      }
      sigma->ax_plus_y_ca(-8.0, (*fccc + *facc) * *ca);
      if (nvirt_) {
        sigma->ax_plus_y_va( 4.0, (*fcvc + *favc) * *ca);
        sigma->ax_plus_y_ca( 4.0, (*fcvc + *favc) % *va);
        sigma->ax_plus_y_vc( 8.0, (*fcva + *fava) ^ *ca);
      }
      sigma->ax_plus_y_ca( 4.0, *fccc * *ca * rdm1);
      if (nvirt_) {
        sigma->ax_plus_y_ca(-4.0, *fcvc % *va * rdm1);
        sigma->ax_plus_y_va(-4.0, *fcvc * *ca * rdm1);
        sigma->ax_plus_y_vc(-2.0, *fcva * rdm1 ^ *ca);
        sigma->ax_plus_y_vc(-2.0, *va * rdm1 ^ *fcca);
        sigma->ax_plus_y_ca(-2.0, *vc % *fcva * rdm1);
        sigma->ax_plus_y_va(-2.0, *vc * *fcca * rdm1);
      }
    }
  }
  sigma->scale(0.5);
  return sigma;
}


Matrix CASSecond::run_trans_natorb() {
  auto trans = make_shared<Matrix>(nact_, nact_);
  VectorB occup(nact_);
  auto cnew = make_shared<Coeff>(*coeff_);
  if (auto* ci=gpu::active_ci()) {
    ci->natural(fci_->rdm1_av()->data(),trans->data(),occup.data(),coeff_->ndim(),
                coeff_->element_ptr(0,nclosed_),cnew->element_ptr(0,nclosed_));
  } else {
    trans->add_diag(2.0);
    blas::ax_plus_y_n(-1.0, fci_->rdm1_av()->data(), nact_ * nact_, trans->data());
    trans->diagonalize(occup);
    cnew->copy_block(0, nclosed_, cnew->ndim(), nact_, coeff_->slice(nclosed_, nocc_) * *trans);
  }
  if (natocc_) {
    cout << " " << endl;
    cout << "  ========       state-averaged       ======== " << endl;
    cout << "  ======== natural occupation numbers ======== " << endl;
    int cnt = 0;
    for (auto& i : occup)
      cout << setprecision(4) << "   Orbital " << cnt++ << " : " << (i < 2.0 ? 2.0 - i : 0.0) << endl;
    cout << "  ============================================ " << endl;
  }
  fci_->rotate_rdms(trans);
  coeff_ = cnew;
  return *trans;
}

void CASSecond::trans_natorb() {
  run_trans_natorb();
}
