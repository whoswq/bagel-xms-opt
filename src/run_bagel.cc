//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: run_bagel.cc
// Copyright (C) 2009 Quantum Simulation Technologies, Inc.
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

#include <sstream>
#include <typeinfo>
#include <src/bagel.h>
#include <src/global.h>
#include <src/util/cuda/options.h>
#include <src/util/cuda/resources.h>
#ifdef BAGEL_CUDA
#include <src/scf/hf/cuda/job.h>
#include <src/multi/casscf/cuda/ci/capacity.h>
#include <future>
#endif
#include <src/pt2/mp2/mp2grad.h>
#include <src/cc/driver.h>
#include <src/adc/driver.h>
#include <src/util/posthf.h>
#include <src/grad/force.h>
#include <src/grad/hess.h>
#include <src/opt/optimize.h>
#include <src/scf/hf/rhf.h>
#include <src/scf/hf/rohf.h>
#include <src/wfn/active_guess/active_guess.h>
#include <src/wfn/localization.h>
#include <src/wfn/dyson.h>
#include <src/casopt/pt2_handoff.h>
#include <src/asd/construct_asd.h>
#include <src/asd/orbital/construct_asd_orbopt.h>
#include <src/asd/dmrg/rasd.h>
#include <src/wfn/molden_to_ref.h>
#include <src/asd/multisite/multisite.h>
#include <src/util/archive.h>
#include <src/util/io/moldenout.h>
#include <src/util/namd/namd_session.h>

using namespace std;
using namespace bagel;

namespace bagel { namespace impl {
  void run_bagel_(shared_ptr<const PTree> idata, cc::Startup* task=nullptr);
} }


namespace {
void run_blocks(const shared_ptr<const PTree>& idata) {
#ifdef BAGEL_CUDA
  // PTree parsing is rank-local. A CUDA context can initialize independently
  // of MPI startup. MPI stays on the main thread, including on worker errors.
  future<void> context;
  cc::Startup task;
  if (auto blocks = idata->get_child_optional("bagel")) {
    const auto last = blocks->size() ? to_lower((*blocks->rbegin())->get<string>("title","")) : "";
    if ((blocks->size()==3 || idata->get<bool>("cc_batch",false)) &&
        posthf::needs_rhf(last)) {
      const auto method = *blocks->rbegin();
      const auto molecule = *blocks->begin();
      const int device = method->get<int>("device",molecule->get<int>("gpu.device",0));
      const bool global=molecule->get<bool>("gpu.enabled",false);
      if (method->get<bool>("gpu",global) && device>=0) {
        if (global || posthf::is_adc(last)) context=async(launch::async | launch::deferred,gpu::initialize_device,device);
        else task=async(launch::async | launch::deferred,bagel::cc::prepare_cuda,device);
      }
    } else if (blocks->size() >= 3 && (last == "casscf" || (last == "smith" &&
        to_lower((*blocks->rbegin())->get<string>("method","")) == "caspt2"))) {
      auto molecule = *blocks->begin();
      const int device = molecule->get<int>("gpu.device",0);
      if (molecule->get<bool>("gpu.enabled",false) && molecule->get<bool>("gpu.pipeline",false) && device>=0)
        context = async(launch::async | launch::deferred,gpu::initialize_device,device);
    }
  }
  static_variables();
  if (context.valid()) context.get();
  impl::run_bagel_(idata,&task);
#else
  impl::run_bagel_(idata);
#endif
}

template<class Input>
void run_input(Input& input) {
#ifndef BAGEL_CUDA
  static_variables();
#endif
  shared_ptr<const PTree> idata = make_shared<const PTree>(input);
  try {
    run_blocks(idata);
  } catch (const gpu::CapacityError&) {
    throw;
  } catch (const exception& e) {
    // Reference or device setup can fail before excited-state dispatch.
    // Propagate that failure to the CLI as well.
    if (auto blocks=idata->get_child_optional("bagel"))
      for (const auto& block : *blocks) {
        const auto title=to_lower(block->get<string>("title",""));
        if (cc::is_cc3(title) || cc::is_eom(title) || posthf::is_adc(title))
          throw cc::EomError(e.what());
      }
    throw;
  }
}
}

void bagel::run_bagel_from_input(const string& input) {
  run_input(input);
}


void bagel::run_bagel_from_json(const string& input) {
  stringstream ss; ss << input;
  run_input(ss);
}


void bagel::impl::run_bagel_(shared_ptr<const PTree> idata, cc::Startup* task) {

  print_header();

  shared_ptr<const Geometry> geom;
  shared_ptr<const Reference> ref;
  shared_ptr<Dimer> dimer;

  map<string, shared_ptr<const void>> saved;
  auto keys = gpu::resolve_blocks(*idata->get_child("bagel"));
  const bool cc_batch=idata->get<bool>("cc_batch",false);
  if (cc_batch) {
    if (!keys->size() || keys->size()%3)
      throw invalid_argument("cc_batch expects independent molecule / hf / CC blocks");
    int device=-2, index=0;
    for (const auto& item : *keys) {
      const auto title=to_lower(item->get<string>("title",""));
      if (index%3==0 && (title!="molecule" || item->get<bool>("gpu.enabled",false)))
        throw invalid_argument("cc_batch requires independent molecules and host RHF");
      if (index%3==1 && title!="hf")
        throw invalid_argument("cc_batch requires RHF before every CC method");
      if (index%3==2) {
        const int current=item->get<bool>("gpu",false) ? item->get<int>("device",0) : -1;
        if (!cc::is_method(title) || (device!=-2 && device!=current))
          throw invalid_argument("cc_batch requires CCSD, CCSD(T), CC3, EOM-CCSD or EOM-CC3 with one common backend and device");
        device=current;
      }
      ++index;
    }
  }
#ifdef BAGEL_CUDA
  unique_ptr<gpu::RHFJob> gpu_job;
  shared_ptr<const PTree> gpu_options;
#endif
  for (auto& item : *keys) {
    if (item->get_child_optional("_gpu"))
      throw runtime_error("_gpu is reserved. Use molecule.gpu to select CUDA.");
    if (!item->get_child_optional("gpu.enabled") || !item->get<bool>("gpu.enabled")) continue;
#ifndef BAGEL_CUDA
    throw runtime_error("GPU requested in a CPU build. Configure with --enable-cuda.");
#else
    if (to_lower(item->get<string>("title", "")) != "molecule")
      throw runtime_error("Enable CUDA in the molecule block");
    gpu_options = item->get_child("gpu");
    gpu_job.reset(new gpu::RHFJob(*keys, *gpu_options));
#endif
  }
  bool dodf = true;
  bool dofmm = false;

  // Optional process-scoped NAMD warm-start context for multi-block JSON or file-based
  // load_ref (continue_geom: false) / save_ref workflows (strict 原子随动轨道传递).
  unique_ptr<namd::WarmStartContext> file_namd_ctx;
  unique_ptr<namd::ScopedWarmStartContext> file_namd_guard;
  string file_namd_history_path;

  // timer for each method
  Timer timer(-1);

  shared_ptr<const Matrix> rhf_fock, rhf_overlap;
  bool request_fock = false, using_guess = false;

  auto dispatch_method_block = [&](shared_ptr<const PTree> itree,
                                   shared_ptr<const Geometry>& cur_geom,
                                   shared_ptr<const Reference>& cur_ref) {
    const string title = to_lower(itree->get<string>("title", ""));
    if (title.empty()) throw runtime_error("title is missing in one of the input blocks");

    if (posthf::needs_rhf(title)) {
      if (!rhf_fock || !cur_ref || cur_ref->geom() != cur_geom)
        throw runtime_error("Post-HF method requires an immediately preceding converged DF-RHF block");
      if (posthf::is_adc(title)) adc::energy(*itree, *cur_ref, *rhf_fock);
      else cc::energy(*itree, *cur_ref, *rhf_fock, task);
      rhf_fock.reset();
      rhf_overlap.reset();
      return;
    }
    if (title == "active_guess") {
      if (!rhf_fock || !cur_ref || cur_ref->geom() != cur_geom)
        throw runtime_error("active_guess must immediately follow a converged RHF or ROHF");
      cur_ref = active_guess::generate(*itree, *cur_ref, *rhf_fock, rhf_overlap.get());
      rhf_fock.reset();
      rhf_overlap.reset();
      using_guess = true;
      return;
    }
    if (using_guess && title != "print" && title != "save_ref") {
      if (title == "casscf" || title == "caspt2")
        itree = active_guess::casscf_input(*itree, *cur_ref);
      // Only the first method consumes these orbitals. Later entries may
      // start from a different geometry or an already optimized reference.
      if (title == "forces" || title == "force" || title == "nacme" || title == "dgrad") {
        const auto input = itree->get_child("method");
        if (input->size() == 0) throw runtime_error("active_guess: missing derivative method");
        const auto first = *input->begin();
        const auto name = to_lower(first->get<string>("title", ""));
        if (name == "caspt2" || name == "casscf") {
          auto methods = make_shared<PTree>();
          methods->push_back(active_guess::casscf_input(*first, *cur_ref));
          auto it = input->begin();
          for (++it; it != input->end(); ++it) methods->push_back(make_shared<PTree>(**it));
          auto forces = make_shared<PTree>(*itree);
          forces->erase("method");
          forces->add_child("method", methods);
          itree = forces;
        }
      }
      using_guess = false;
    }

    if (title == "namd_config") {
      auto ncfg = namd::parse_namd_config(itree, /*default_enabled=*/true);
      file_namd_guard.reset();
      file_namd_ctx.reset(new namd::WarmStartContext(ncfg));
      file_namd_guard.reset(new namd::ScopedWarmStartContext(file_namd_ctx.get()));
      file_namd_history_path = ncfg.history_file;
      if (!file_namd_history_path.empty())
        file_namd_ctx->load_history_file(file_namd_history_path, cur_geom);
      return;
    }

    if (title == "molecule") {
#ifdef BAGEL_CUDA
      if (gpu_job) cur_geom = gpu_job->geometry(itree);
      else
#endif
        cur_geom = cur_geom ? make_shared<Geometry>(*cur_geom, itree) : make_shared<Geometry>(itree);
      if (itree->get<bool>("restart", false))
        cur_ref.reset();
      if (cur_ref) {
        const bool plain_real_ref = (cur_ref->coeff() != nullptr) && (typeid(*cur_ref) == typeid(Reference));
        const bool is_unrestricted = (cur_ref->coeffB() != nullptr);
        if (auto* nctx = namd::active_context()) {
          if (plain_real_ref && !is_unrestricted) {
            nctx->commit_step();
            const double dt_fs = itree->get<double>("dt_fs", 0.5);
            nctx->begin_step(-1, dt_fs);
            const auto pred = nctx->predict_orbitals_for_geometry(cur_geom, dt_fs);
            if (pred.success && pred.C_pred) {
              const int nv = static_cast<int>(pred.C_pred->mdim()) - cur_ref->nclosed() - cur_ref->nact();
              cur_ref = make_shared<Reference>(cur_geom, pred.C_pred, cur_ref->nclosed(), cur_ref->nact(),
                                               max<int>(0, nv), cur_ref->energy());
            } else if (cur_ref->geom() && namd::geometries_atom_following_compatible(*cur_ref->geom(), *cur_geom)) {
              cur_ref = cur_ref->project_coeff_atomic_following(cur_geom);
            } else {
              cur_ref = cur_ref->project_coeff(cur_geom);
            }
          } else if (plain_real_ref && cur_ref->geom() &&
                     namd::geometries_atom_following_compatible(*cur_ref->geom(), *cur_geom)) {
            cur_ref = cur_ref->project_coeff_atomic_following(cur_geom);
          } else {
            cur_ref = cur_ref->project_coeff(cur_geom);
          }
        } else if (plain_real_ref && cur_ref->geom() &&
                   namd::geometries_atom_following_compatible(*cur_ref->geom(), *cur_geom)) {
          cur_ref = cur_ref->project_coeff_atomic_following(cur_geom);
        } else {
          cur_ref = cur_ref->project_coeff(cur_geom);
        }
      }
      if (!itree->get<string>("molden_file", "").empty())
        cur_ref = molden_to_ref(cur_geom, itree);
      return;
    }

    if (!cur_geom) {
      if (title != "continue" && !(title == "relsmith" && itree->get<string>("method", "") == "continue") && title != "load_ref")
        throw runtime_error("molecule block is missing");
    } else {
      if (!itree->get<bool>("df",true)) dodf = false;
#ifdef BAGEL_CUDA
      // HF may run without a host tensor. Orbital projection and export
      // need no DF data. CASSCF still goes through the normal DF check.
      if (gpu_job && (title == "hf" || title == "uhf" || title == "rohf")) {
        cur_ref = gpu_job->compute(itree, cur_geom, cur_ref, request_fock ? &rhf_fock : nullptr,
                                   request_fock ? &rhf_overlap : nullptr);
        return;
      }
#endif
      const bool export_guess = using_guess && (title == "print" || title == "save_ref");
      if (!export_guess && dodf && !cur_geom->df() && !cur_geom->do_periodic_df() && !dofmm) throw runtime_error("It seems that DF basis was not specified in molecule block");
    }

    if ((title == "smith" || title == "relsmith" || title == "fci") && cur_ref == nullptr)
      if (itree->get<string>("method", "") != "continue")
        throw runtime_error(title + " needs a reference");

    if ((title == "hf" || title == "rohf") && request_fock) {
      if (cur_geom->magnetism() || cur_geom->do_periodic_df())
        throw runtime_error("active_guess requires molecular real RHF or ROHF");
      auto solve = [&](auto& solver) {
        solver.compute(&rhf_fock);
        rhf_overlap = solver.ao_overlap();
        if (!rhf_fock) throw runtime_error("HF did not converge before the next method");
        cur_ref = solver.conv_to_ref();
      };
      if (title == "rohf") {
        ROHF solver(itree, cur_geom, cur_ref);
        solve(solver);
      } else {
        RHF solver(itree, cur_geom, cur_ref);
        solve(solver);
      }
    } else if (title == "optimize") {

      auto opt = make_shared<Optimize>(itree, cur_geom, cur_ref);
      opt->compute();
      cur_ref = opt->conv_to_ref();
      cur_geom = opt->geometry();

    } else if (title == "forces" || title == "force" || title == "nacme" || title == "dgrad") {
      // "forces" does many force calculations at once (SA-CASSCF and MS-CASPT2)

      auto force = make_shared<Force>(itree, cur_geom, cur_ref);
      force->compute();
      cur_ref = force->conv_to_ref();

    } else if (title == "hessian") {

      auto hess = make_shared<Hess>(itree, cur_geom, cur_ref);
      hess->compute();
      cur_ref = hess->conv_to_ref();

#ifndef DISABLE_SERIALIZATION
    } else if (title == "load_ref") {
      const string name = itree->get<string>("file", "reference");
      if (name == "") throw runtime_error("Please provide a filename for the Reference object to be read.");
      IArchive archive(name);
      shared_ptr<Reference> ptr;
      archive >> ptr;
      cur_ref = shared_ptr<Reference>(ptr);
      if (itree->get<bool>("continue_geom", true)) {
        cout << endl << "  Using the geometry in the archive file " << endl << endl;
        cur_geom = cur_ref->geom();
      } else {
        if (!cur_geom)
          throw runtime_error("load_ref with continue_geom=false requires a prior molecule block");
        // Strict 原子随动轨道传递 / load_ref (continue_geom: false)
        const bool plain_real_ref = cur_ref && (cur_ref->coeff() != nullptr) && (typeid(*cur_ref) == typeid(Reference));
        const bool is_unrestricted = cur_ref && (cur_ref->coeffB() != nullptr);
        const bool has_namd_node = (itree->get_child_optional("namd") != nullptr) ||
                                   itree->get<bool>("load_namd_history", false);
        if (has_namd_node && plain_real_ref && !is_unrestricted) {
          namd::ScopedForbidCrossGeometryOverlap forbid_guard;
          auto ncfg = namd::parse_namd_config(itree, /*default_enabled=*/true);
          if (ncfg.history_file.empty())
            ncfg.history_file = name + ".namd_history";
          file_namd_guard.reset();
          file_namd_ctx.reset(new namd::WarmStartContext(ncfg));
          file_namd_guard.reset(new namd::ScopedWarmStartContext(file_namd_ctx.get()));
          file_namd_history_path = ncfg.history_file;
          const bool loaded_hist = file_namd_ctx->load_history_file(file_namd_history_path, cur_ref->geom());
          if (!loaded_hist || file_namd_ctx->history_size() == 0)
            file_namd_ctx->seed_from_reference(cur_ref, 0.0);
          const double dt_fs = itree->get<double>("dt_fs", 0.5);
          file_namd_ctx->begin_step(-1, dt_fs);
          const auto pred = file_namd_ctx->predict_orbitals_for_geometry(cur_geom, dt_fs);
          cout << endl << "  Using 原子随动轨道传递 / load_ref (continue_geom: false): "
               << pred.method_used << " (k=" << pred.used_frames
               << ", sigma_min_a=" << fixed << setprecision(5) << pred.sigma_min_active
               << ", cross_ovlp_calls=" << namd::cross_geometry_overlap_call_count() << ")"
               << defaultfloat << endl << endl;
          if (pred.success && pred.C_pred) {
            const int nv = static_cast<int>(pred.C_pred->mdim()) - cur_ref->nclosed() - cur_ref->nact();
            cur_ref = make_shared<Reference>(cur_geom, pred.C_pred, cur_ref->nclosed(), cur_ref->nact(),
                                             max<int>(0, nv), cur_ref->energy());
          } else if (cur_ref->geom() && namd::geometries_atom_following_compatible(*cur_ref->geom(), *cur_geom)) {
            cur_ref = cur_ref->project_coeff_atomic_following(cur_geom);
          } else {
            cur_ref = cur_ref->project_coeff(cur_geom);
          }
        } else {
          cout << endl << "  Using the coefficient projected to the input geometry (原子随动轨道传递 / load_ref continue_geom: false)" << endl << endl;
          if (plain_real_ref && cur_ref->geom() && namd::geometries_atom_following_compatible(*cur_ref->geom(), *cur_geom))
            cur_ref = cur_ref->project_coeff_atomic_following(cur_geom);
          else
            cur_ref = cur_ref->project_coeff(cur_geom);
        }
      }
      if (itree->get<bool>("extract_average_rdms", false)) {
        vector<int> rdm_states = itree->get_vector<int>("rdm_state");
        cur_ref = cur_ref->extract_average_rdm(rdm_states);
      }

    } else if (title == "save_ref") {
      const string name = itree->get<string>("file", "reference");
      OArchive archive(name);
      archive << cur_ref;
      const bool save_hist = (itree->get_child_optional("namd") != nullptr) ||
                             itree->get<bool>("save_namd_history", false) ||
                             (file_namd_ctx != nullptr);
      if (save_hist) {
        if (!file_namd_ctx) {
          auto ncfg = namd::parse_namd_config(itree, /*default_enabled=*/true);
          file_namd_ctx.reset(new namd::WarmStartContext(ncfg));
          file_namd_guard.reset(new namd::ScopedWarmStartContext(file_namd_ctx.get()));
        }
        file_namd_ctx->commit_step();
        if (file_namd_ctx->history_size() == 0 && cur_ref && cur_ref->geom() && cur_ref->coeff())
          file_namd_ctx->seed_from_reference(cur_ref, 0.0);
        string hpath = file_namd_history_path;
        if (auto nsub = itree->get_child_optional("namd"))
          hpath = nsub->get<string>("history_file", hpath);
        if (hpath.empty())
          hpath = name + ".namd_history";
        file_namd_ctx->save_history_file(hpath);
      }
#endif
    } else if (title == "dimerize") { // dimerize forms the dimer object, does a scf calculation, and then localizes
      const string form = itree->get<string>("form", "displace");
      if (form == "d" || form == "disp" || form == "displace") {
        if (static_cast<bool>(cur_ref))
          dimer = make_shared<Dimer>(itree, cur_ref);
        else
          throw runtime_error("dimerize needs a reference calculation (for now)");
      } else if (form == "r" || form == "refs") {
        vector<shared_ptr<const Reference>> dimer_refs;
        auto units = itree->get_vector<string>("refs", 2);
        for (auto& ikey : units) {
          auto tmp = saved.find(ikey);
          if (tmp == saved.end()) throw runtime_error(string("No reference found with name: ") + ikey);
          else dimer_refs.push_back(static_pointer_cast<const Reference>(tmp->second));
        }

        dimer = make_shared<Dimer>(itree, dimer_refs.at(0), dimer_refs.at(1));
      } else if (form == "linked") {
        dimer = make_shared<Dimer>(itree, cur_ref, /*linked=*/true);
      }

      dimer->scf(itree);

      cur_geom = dimer->sgeom();
      cur_ref = dimer->sref();
    } else if (title == "asd") {
      auto asd = construct_ASD(itree, dimer);
      asd->compute();
    } else if (title == "asd_orbitaloptimize" || title == "asd_orbopt") {
      auto asd = construct_ASD_OrbOpt(itree, dimer);
      asd->compute();
      cur_ref = dimer->sref();
    } else if (title == "multisite") {
      auto multisite = make_shared<MultiSite>(itree, cur_ref);
      cur_ref = multisite->mref();
    } else if (title == "asd_dmrg") {
      auto asd_dmrg = make_shared<RASD>(itree, cur_ref);
      asd_dmrg->project_active();
      asd_dmrg->sweep();
      cur_ref = asd_dmrg->sref();
    } else if (title == "localize") {
      if (cur_ref == nullptr) throw runtime_error("Localize needs a reference");
      if (cur_ref->coeffB()) throw runtime_error("Localize is not implemented for UHF/ROHF");

      string localizemethod = itree->get<string>("algorithm", "pm");
      shared_ptr<OrbitalLocalization> localization;
      if (localizemethod == "region") {
        localization = make_shared<RegionLocalization>(itree, cur_ref);
      }
      else if (localizemethod == "pm" || localizemethod == "pipek" || localizemethod == "mezey" || localizemethod == "pipek-mezey")
        localization = make_shared<PMLocalization>(itree, cur_ref);
      else throw runtime_error("Unrecognized orbital localization method");

      shared_ptr<const Coeff> new_coeff = make_shared<const Coeff>(*localization->localize());
      cur_ref = make_shared<const Reference>(*cur_ref, new_coeff);

    } else if (title == "print") {

      const bool orbitals = itree->get<bool>("orbitals", false);
      const bool vibration = itree->get<bool>("vibration", false);
      const string out_file = itree->get<string>("file", "out.molden");

      if (mpi__->rank() == 0) {
        MoldenOut mfs(out_file);
        mfs << cur_geom;
        if (orbitals || vibration) mfs << cur_ref;
      }
    } else if (title == "dyson") {
      shared_ptr<DysonOrbitals> dyson = make_shared<DysonOrbitals>(itree);
      dyson->compute();
      dyson->print_results();
      dyson->write_molden();
    } else {
      // otherwise, they are considered single point energy calculation
      tie(ignore, cur_ref) = get_energy(title, itree, cur_geom, cur_ref);
    }
  };

  unique_ptr<casopt::PT2Handoff> handoff;
  size_t point=0;
  for (auto it = keys->begin(); it != keys->end(); ++it) {
    auto itree = *it;
    const string title = to_lower(itree->get<string>("title", ""));
    if (title.empty()) throw runtime_error("title is missing in one of the input blocks");

    if (cc_batch && title=="molecule") {
      // Never project or recycle a wavefunction between independent jobs.
      ref.reset();
      geom.reset();
      cout<<"CC_POINT index="<<++point<<endl;
    }
    auto next = std::next(it);
    const auto consumer = next == keys->end() ? string() : to_lower((*next)->get<string>("title",""));
    request_fock = ((title == "hf" || title == "rohf") && consumer == "active_guess") ||
                   (title == "hf" && posthf::needs_rhf(consumer));
    if (request_fock && consumer != "active_guess" && !itree->get<bool>("df", true))
      throw runtime_error("Post-HF method requires DF-RHF");
    if (title == "casscf" && next != keys->end() && casopt::accepts_packed(**next) &&
        mpi__->size()==1)
      handoff.reset(new casopt::PT2Handoff());
#ifdef BAGEL_CUDA
    using gpu::plan::EnergyConsumer;
    gpu::plan::EnergyRequest request;
    if (title=="casscf" && itree->get<string>("saveref","").empty()) {
      if (next==keys->end()) request.consumer=EnergyConsumer::final;
      else if (std::next(next)==keys->end() && to_lower((*next)->get<string>("title",""))=="smith" &&
               to_lower((*next)->get<string>("method",""))=="caspt2" &&
               (*next)->get<bool>("xms",true) && (*next)->get<bool>("sssr",true) &&
               (*next)->get<bool>("ms",true) && (*next)->get<bool>("shift_imag",false) &&
               (*next)->get<string>("ci_basis","")=="csf" &&
               (*next)->get<bool>("smith_opt.gpu_rdm",false) &&
               (*next)->get<bool>("smith_opt.gpu_residual",false) && !(*next)->get<bool>("_grad",false)) {
        const auto pt2=*next;
        request.consumer=EnergyConsumer::xms;
        request.frozen=pt2->get<int>("ncore",pt2->get<bool>("frozen",true) && geom ? geom->num_count_ncore_only()/2 : 0);
        request.frozen_virtual=pt2->get<int>("nfrozenvirt",0);
        request.ram=!pt2->get<bool>("smith_opt.rma_scratch.enabled",true) ||
                    pt2->get<string>("smith_opt.rma_scratch.dir","/dev/shm")=="/dev/shm";
        request.device_limit=size_t(std::max(0,pt2->get<int>("smith_opt.gpu_device_mib",0)))<<20;
      }
    }
    gpu::plan::EnergyScope energy_scope(request);
#endif
    if (title == "namd_session") {
      namd::run_persistent_namd_session(itree, geom, ref, dispatch_method_block);
    } else if (title == "namd_self_test") {
      namd::run_namd_self_test(itree);
    } else {
      dispatch_method_block(itree, geom, ref);
    }

    if (title=="nevpt2" || title=="smith") handoff.reset();

    // Save functionality
    string saveref = itree->get<string>("saveref", "");
    if (saveref != "") { saved.insert(make_pair(saveref, static_pointer_cast<const void>(ref))); }

    cout << endl;
    mpi__->barrier();
    timer.tick_print("Method: " + title);
    cout << endl;

  }

  print_footer();
}

