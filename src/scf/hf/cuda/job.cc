// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/util/posthf.h>
#include <bagel_config.h>
#include <src/scf/hf/cuda/job.h>
#include <src/df/coulomb_metric.h>
#include <src/casopt/pt2_handoff.h>
#include <src/scf/hf/cuda/resident.h>
#include <src/scf/hf/cuda/options.h>
#include <src/wfn/geometry.h>
#include <src/util/string_util.h>
#include <src/util/cuda/ozaki.h>
#include <src/util/parallel/thread_budget.h>
#include <iterator>

using namespace std;
using namespace bagel;

namespace {
// PTree::get(key, default) silently uses the default on conversion failure.
// A present but malformed device, budget or verification flag must fail.
template <typename T>
T option(const PTree& input, const string& key, T fallback) {
  return input.get_child_optional(key) ? input.get<T>(key) : fallback;
}
}

gpu::RHFJob::RHFJob(const PTree& blocks, const PTree& opt) : options_(new RHFOptions(blocks, opt)) {}

gpu::RHFJob::~RHFJob() = default;

gpu::RHFOptions::RHFOptions(const PTree& blocks, const PTree& opt) {
  if (mpi__->size() != 1 || blocks.size() < 2)
    throw runtime_error("CUDA requires one rank and molecule + hf, uhf or rohf");
  auto it = blocks.begin();
  auto mol = *it;
  auto hf = *(++it);
  const auto method = to_lower(hf->get<string>("title", ""));
  const bool open_shell = method == "uhf" || method == "rohf";
  if (to_lower(mol->get<string>("title", "")) != "molecule" || (!open_shell && method != "hf") ||
      mol->get<string>("df_basis", "").empty() || mol->get_child_optional("primitive_vectors") ||
      mol->get<bool>("cfmm", false) || mol->get<bool>("cartesian", false) || !hf->get<bool>("df", true) ||
      hf->get<bool>("restart", false) || hf->get<bool>("_gradient", false) || !option(opt, "fock", true))
    throw runtime_error("CUDA requires a molecular spherical DF-HF single point with a fitting basis and GPU Fock");
  if (open_shell && (!mol->get<string>("molden_file", "").empty() ||
                     (method == "uhf" && blocks.size() != 2)))
    throw runtime_error("CUDA open-shell HF requires an atomic guess and UHF must be standalone");

  shared_ptr<const PTree> guess, cas;
  bool adjacent=false, adc=false;
  for (++it; it != blocks.end(); ++it) {
    auto block = *it;
    const auto title = to_lower(block->get<string>("title", ""));
    const bool derivative = title == "forces" || title == "force" || title == "nacme" || title == "dgrad";
    if (open_shell) {
      if (!cas && title != "active_guess" && title != "casscf" && !derivative)
        throw runtime_error("CUDA ROHF chaining supports CASSCF and SS-SR XMS-CASPT2");
      if (cas && (title != "smith" || std::next(it) != blocks.end() ||
          to_lower(block->get<string>("method","caspt2")) != "caspt2" ||
          !option(*block,"xms",true) || !option(*block,"sssr",true) ||
          !option(*block,"ms",true) || option(*block,"_grad",false)))
        throw runtime_error("CUDA ROHF supports only SS-SR XMS-CASPT2 energy after CASSCF");
    }
    if (!guess && !cas && title == "active_guess") guess = block;
    else if (!cas && title == "casscf") cas = block;
    else if (!guess && !cas && !open_shell && posthf::needs_rhf(title) &&
             std::next(it) == blocks.end()) {
      // ADC uses the same canonical metric and raw factors as RHF.
      // Explicit left whitening requires a separate host representation.
      adc=posthf::is_adc(title) && to_lower(option(opt,"whitening",string("auto")))=="auto";
      host = adc && option(opt,"pipeline",false) ? HostDF::Overlap : HostDF::Immediate;
      if (host==HostDF::Overlap && option(*block,"gpu",true) && option(*block,"reuse_df",true) &&
          option(*block,"device",0)==option(opt,"device",0) && !option(*block,"device_mib",0) &&
          option(*block,"memory_fraction",.95)>=option(opt,"memory_fraction",.8)) {
        // A smaller consumer budget may force a fresh, tiled AO upload.
        retain_adc_df = true;
      }
    }
    else if (cas && title == "nevpt2") {
      keep_host_ao |= !adjacent || !casopt::accepts_packed(*block);
    } else if (!cas && derivative) {
      // Analytic derivatives build their own CASSCF reference. Both the Z
      // equations and the DF derivatives need the original host AO tensor.
      const auto methods = block->get_child_optional("method");
      if (std::next(it) != blocks.end() || option(*block, "numerical", false) ||
          !methods || methods->size() != 1)
        throw runtime_error("CUDA requires a final analytic derivative block with one CASSCF or XMS-CASPT2 method");
      cas = *methods->begin();
      const auto name = to_lower(cas->get<string>("title", ""));
      if ((name != "casscf" && !(name == "caspt2" && option(*cas, "smith.xms", false))) ||
          cas->get_child_optional("_gpu") || cas->get<string>("algorithm", "second") != "second")
        throw runtime_error("CUDA derivatives require CASSCF or XMS-CASPT2 with a second-order reference");
      if (open_shell && name == "caspt2" &&
          (!option(*cas,"smith.sssr",true) || !option(*cas,"smith.ms",true)))
        throw runtime_error("CUDA ROHF derivatives require multistate SS-SR XMS-CASPT2");
      keep_host_ao = true;
#ifdef COMPILE_SMITH
    } else if (cas && title == "smith") {
      // A sole adjacent consumer can also audit the same triangle on CPU.
      keep_host_ao |= !adjacent || !casopt::accepts_packed(*block);
#endif
    } else if (cas && title == "save_ref") {
      adjacent=false;
      continue;
    }
    else if (!guess || cas || (title != "print" && title != "save_ref"))
      throw runtime_error("CUDA expects hf, optional active_guess with print/save_ref, then optional casscf with save_ref or a supported PT2 energy");
    adjacent=title=="casscf";
  }
  if (open_shell && blocks.size() > 2 &&
      (!guess || !cas || option(*hf,"nopen",1) != 1 || option(*cas,"nspin",1) != 1 ||
       cas->get<string>("ci_basis","") != "csf" || cas->get<string>("algorithm","second") != "second"))
    throw runtime_error("CUDA ROHF requires active_guess and doublet CSF CASSCF before optional SS-SR XMS-CASPT2");
  if (option(*hf, "compensated_df", false))
    throw runtime_error("hf.compensated_df selects the CPU reference only");
  integrals = option(opt, "integrals", true);
  verify = option(opt, "verify", false);
  auto& cfg = df;
  cfg.open_shell = open_shell;
  cfg.device = option(opt, "device", 0);
  cfg.fraction = option(opt, "memory_fraction", 0.8);
  cfg.storage = parse_storage(option(opt, "df_storage", string("auto")));
  cfg.pipeline = option(opt, "pipeline", false);
  const bool atomic = mol->get<string>("molden_file", "").empty();
  resident_scf = option(opt, "resident_scf", cfg.pipeline && atomic && resident_scf_available());
  const auto mode = option(opt, "precision", string("fast"));
  const ozaki::Policy precision(mode);
  if (open_shell) {
    if (!resident_scf && (cfg.pipeline || !precision.fp64))
      cout << "GPU_FALLBACK stage=" << method << " reason=nonresident backend=cuda_fp64" << endl;
    if (!resident_scf) cfg.pipeline = false;
    cout << "  CUDA_OPEN_HF method=" << method << " precision=" << (resident_scf ? mode : "fp64")
         << " scf=" << (resident_scf ? "device" : "host") << " jk=cuda" << endl;
  }
  // The resident solver owns the precision transition and DIIS history.
  // Host-controlled and verification paths keep native arithmetic.
  if (adc && resident_scf) {
    // A mixed SCF can shift the absolute MP2 energy even when the
    // excitation gaps agree. Keep the entire reference in FP64.
    cfg.setup_moduli = cfg.iteration_moduli = 0;
    cout << "  CUDA_ADC_REFERENCE precision=fp64" << endl;
  } else if (resident_scf) {
    cfg.setup_moduli = precision.setup;
    cfg.iteration_moduli = precision.iteration;
  }
  const auto whitening = to_lower(option(opt, "whitening", string("auto")));
  if (whitening != "auto" && (whitening != "spectral" || !cfg.ozaki2()))
    throw runtime_error("gpu.whitening accepts auto or spectral on an Ozaki II pipeline");
  if (cfg.pipeline) {
    metric_inverse = !cfg.ozaki2() ? MetricInverse::FP64 :
                     whitening == "spectral" ? MetricInverse::Spectral : MetricInverse::Cholesky;
  }
  chol_svd = request_chol_svd(*mol);
  if (chol_svd && cfg.pipeline)
    throw runtime_error("molecule.df_metric=chol_svd requires gpu.pipeline=false and gpu.resident_scf=false");
  // The host-controlled path needs a symmetric inverse, including when
  // checking J/K against a second, independently evaluated Coulomb metric.
  if (integrals && !cfg.pipeline && !mol->get_child_optional("df_metric"))
    chol_svd = true;
  cfg.profile = option(opt, "profile", false);
  if (cfg.device < 0 || !(cfg.fraction > 0 && cfg.fraction <= 1))
    throw runtime_error("CUDA requires device >= 0 and 0 < memory_fraction <= 1");
  const bool packed = cfg.storage == Storage::Packed || cfg.storage == Storage::Stream;
  if (!integrals && cfg.storage == Storage::Direct)
    throw runtime_error("Direct DF needs GPU integrals");
  if (cfg.pipeline && (!integrals || verify || (!packed && cfg.storage != Storage::Auto)))
    throw runtime_error("gpu.pipeline requires CUDA integrals, auto/packed/stream storage and verify=false");
  if (resident_scf && (!cfg.pipeline || !atomic))
    throw runtime_error("gpu.resident_scf requires the RHF pipeline and atomic guess");

  if (!open_shell && !precision.fp64 && !resident_scf)
    cout << "GPU_FALLBACK stage=rhf reason=nonresident backend=native" << endl;
  if (!integrals || verify) host = HostDF::Immediate;
  if (cas) {
    const bool device_cas = option(*cas,"casscf_opt.gpu.enabled",false);
    if (device_cas && (cas->get<bool>("restart", false)
        || !cas->get<bool>("casscf_opt.enabled", false) || !cas->get<bool>("df", true)))
      throw runtime_error("CUDA after HF requires DF-CASSCF with casscf_opt enabled");
    host = HostDF::Immediate;
    // Raw leases and host AO have the same metric. Left-whitened leases use
    // (WB, I) and cannot share the host derivative representation (B, M).
    const bool compatible = device_cas && option(*cas,"casscf_opt.gpu.device",0)==cfg.device &&
        option(*cas,"casscf_opt.gpu.memory_fraction",.8)>=cfg.fraction &&
        !(left_whitener_only(metric_inverse) && (keep_host_ao ||
          option(*cas, "casscf_opt.gpu.precision", string("fast"))=="fp64"));
    if (compatible && cfg.pipeline &&
        option(*cas, "casscf_opt.gpu.reuse_cas_df", true) &&
        cas->get<string>("casscf_opt.df_store", "packed_whitened") == "packed_whitened" &&
        cas->get<string>("casscf_opt.hessian", "df_projected") == "df_projected" &&
        cas->get<string>("casscf_opt.denominator", "exact_batched") == "exact_batched" &&
        cas->get<bool>("casscf_opt.active_cache", true) &&
        cas->get<string>("casscf_opt.optimizer_model", "auto") != "so_sci_lbfgs" &&
        cas->get<string>("external_rdm", "").empty() &&
        cas->get<string>("optimizer", "trah") == "trah" &&
        cas->get<string>("algorithm", "second") == "second" && atomic) {
      cas_closed = cas->get<int>("nclosed", -1);
      cas_active = guess ? guess->get<int>("nact") : cas->get<int>("nact", 0);
      if (guess) guess_electrons = guess->get<int>("nelec");
      if (cas_closed != 0 && cas_active > 0) host = HostDF::Overlap;
    }
#ifdef _OPENMP
    if (option(opt, "overlap_cas_df", true) && cfg.pipeline && mol->get<string>("molden_file", "").empty()
        && resources__->max_num_threads() > 1)
      host = HostDF::Overlap;
#endif
  }
}

shared_ptr<const Geometry> gpu::RHFJob::geometry(shared_ptr<const PTree> input) const {
  const size_t budget = thread_budget::available_extra_worker_bytes(0, 0);
  if (options_->host != HostDF::None && !budget)
    throw runtime_error("Insufficient host memory for the DF tensor");
  const auto setup = options_->host == HostDF::Immediate ? Geometry::DFSetup::Build : Geometry::DFSetup::Defer;
  if (options_->chol_svd && !input->get_child_optional("df_metric")) {
    auto reference = make_shared<PTree>(*input);
    reference->put("df_metric", string("chol_svd"));
    input = std::move(reference);
  }
  auto geom = make_shared<Geometry>(input, setup, budget);
  if (geom->magnetism() || !geom->spherical() || !geom->naux() || !geom->nbasis())
    throw runtime_error("CUDA DF-HF requires nonmagnetic spherical primary and fitting bases");
  return geom;
}
