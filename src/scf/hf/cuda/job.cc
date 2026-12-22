// SPDX-License-Identifier: GPL-3.0-or-later
#include <bagel_config.h>
#include <src/scf/hf/cuda/job.h>
#include <src/casopt/pt2_handoff.h>
#include <src/scf/hf/cuda/resident.h>
#include <src/scf/hf/cuda/options.h>
#include <src/wfn/geometry.h>
#include <src/util/string_util.h>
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
    throw runtime_error("CUDA requires one rank and molecule + hf with optional active_guess and casscf");
  auto it = blocks.begin();
  auto mol = *it;
  auto hf = *(++it);
  if (to_lower(mol->get<string>("title", "")) != "molecule" || to_lower(hf->get<string>("title", "")) != "hf" ||
      mol->get<string>("df_basis", "").empty() || mol->get_child_optional("primitive_vectors") ||
      mol->get<bool>("cfmm", false) || mol->get<bool>("cartesian", false) || !hf->get<bool>("df", true) ||
      hf->get<bool>("restart", false) || hf->get<bool>("_gradient", false) || !option(opt, "fock", true))
    throw runtime_error("CUDA requires a molecular spherical DF-RHF single point with a fitting basis and GPU Fock");

  shared_ptr<const PTree> guess, cas;
  bool adjacent=false;
  for (++it; it != blocks.end(); ++it) {
    auto block = *it;
    const auto title = to_lower(block->get<string>("title", ""));
    if (!guess && !cas && title == "active_guess") guess = block;
    else if (!cas && title == "casscf") cas = block;
    else if (cas && title == "nevpt2") {
      keep_host_ao |= !adjacent || !casopt::accepts_packed(*block);
    } else if (!cas && (title == "forces" || title == "force" || title == "nacme" || title == "dgrad")) {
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
  if (option(*hf, "compensated_df", false))
    throw runtime_error("hf.compensated_df selects the CPU reference only");
  integrals = option(opt, "integrals", true);
  verify = option(opt, "verify", false);
  reference_metric = option(opt, "reference_metric", false);
  const auto inverse = to_lower(option(opt, "metric_inverse", string("cpu")));
  if (inverse == "fp64")
    metric_inverse = MetricInverse::FP64;
  else if (inverse == "ozaki2")
    metric_inverse = MetricInverse::Ozaki2;
  else if (inverse == "ozaki2_gemm")
    metric_inverse = MetricInverse::Ozaki2Gemm;
  else if (inverse == "projected_cholesky")
    metric_inverse = MetricInverse::ProjectedCholesky;
  else if (inverse == "spectral")
    metric_inverse = MetricInverse::Spectral;
  else if (inverse != "cpu")
    throw runtime_error("gpu.metric_inverse must be cpu, fp64, ozaki2, ozaki2_gemm, projected_cholesky or spectral");
  if (!integrals && metric_inverse != MetricInverse::CPU)
    throw runtime_error("GPU metric inversion requires gpu.integrals=true");
  auto& cfg = df;
  cfg.device = option(opt, "device", 0);
  cfg.fraction = option(opt, "memory_fraction", 0.8);
  cfg.storage = parse_storage(option(opt, "df_storage", string("auto")));
  cfg.ozaki2 = option(opt, "ozaki2", false);
  cfg.pipeline = option(opt, "pipeline", false);
  if (left_whitener_only(metric_inverse) && !cfg.pipeline)
    throw runtime_error("gpu.metric_inverse=" + inverse + " requires gpu.pipeline=true");
  const bool atomic = mol->get<string>("molden_file", "").empty();
  adaptive_scf = option(opt, "adaptive_scf", option(opt, "adaptive_precision", false));
  resident_scf = option(opt, "resident_scf", cfg.pipeline && atomic &&
                        (cas || adaptive_scf) && resident_scf_available());
  if (resident_scf && cas && !reference_metric && !opt.get_child_optional("metric_inverse"))
    metric_inverse = MetricInverse::FP64;
  // Preserve the reference projector through whitening. Whitening error
  // persists across every SCF step and cannot be fixed by DIIS.
  cfg.adaptive_reference = adaptive_scf && resident_scf && reference_metric &&
                           metric_inverse == MetricInverse::CPU;
  cfg.metric_moduli = option(opt, "ozaki2_metric_moduli", 18);
  if (cfg.metric_moduli < 12 || cfg.metric_moduli > 20)
    throw runtime_error("gpu.ozaki2_metric_moduli must be between 12 and 20");
  cfg.exchange_moduli = option(opt, "ozaki2_exchange_moduli", 14);
  cfg.profile = option(opt, "profile", false);
  if (cfg.device < 0 || !(cfg.fraction > 0 && cfg.fraction <= 1))
    throw runtime_error("CUDA requires device >= 0 and 0 < memory_fraction <= 1");
  const bool packed = cfg.storage == Storage::Packed || cfg.storage == Storage::Stream;
  if (!integrals && cfg.storage == Storage::Direct)
    throw runtime_error("Direct DF needs GPU integrals");
  if (cfg.pipeline && (!integrals || verify || (!packed && cfg.storage != Storage::Auto)))
    throw runtime_error("gpu.pipeline requires CUDA integrals, auto/packed/stream storage and verify=false");
  if (cfg.pipeline && !cfg.ozaki2 && (!resident_scf || adaptive_scf || metric_inverse != MetricInverse::FP64))
    throw runtime_error("Native FP64 gpu.pipeline requires resident_scf=true, adaptive_scf=false and metric_inverse=fp64");
  if (cfg.ozaki2 && !cfg.pipeline && cfg.storage != Storage::Auto && cfg.storage != Storage::Dense)
    throw runtime_error("gpu.ozaki2 requires dense DF storage");
  if (resident_scf && (!cfg.pipeline || !atomic))
    throw runtime_error("gpu.resident_scf requires the RHF pipeline and atomic guess");

  if (!integrals || verify) host = HostDF::Immediate;
  if (cas) {
    const bool device_cas = option(*cas,"casscf_opt.gpu.enabled",false);
    if (device_cas && (cas->get<bool>("restart", false)
        || !cas->get<bool>("casscf_opt.enabled", false) || !cas->get<bool>("df", true)))
      throw runtime_error("CUDA after HF requires DF-CASSCF with casscf_opt enabled");
    host = HostDF::Immediate;
    // Raw leases and host AO have the same metric. Spectral leases use
    // (WB, I) and cannot share the host derivative representation (B, M).
    const bool compatible = device_cas && option(*cas,"casscf_opt.gpu.device",0)==cfg.device &&
        option(*cas,"casscf_opt.gpu.memory_fraction",.8)>=cfg.fraction &&
        !(keep_host_ao && metric_inverse==MetricInverse::Spectral);
    if (compatible && cfg.pipeline &&
        option(*cas, "casscf_opt.gpu.reuse_cas_df", metric_inverse != MetricInverse::Spectral) &&
        metric_inverse != MetricInverse::ProjectedCholesky &&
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
  auto geom = make_shared<Geometry>(input, setup, budget);
  if (geom->magnetism() || !geom->spherical() || !geom->naux() || !geom->nbasis())
    throw runtime_error("CUDA DF-RHF requires nonmagnetic spherical primary and fitting bases");
  return geom;
}
