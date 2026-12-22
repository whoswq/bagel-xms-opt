// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/scf/hf/cuda/job.h>
#include <src/scf/hf/cuda/options.h>
#include <src/scf/hf/cuda/resident.h>
#include <src/scf/atomicdensities.h>
#include <src/scf/hf/rhf.h>
#include <src/scf/hf/rhf_backend.h>
#include <src/df/deferred_df.h>
#include <src/df/cuda/resident_df.h>
#include <src/mat1e/kinetic.h>
#include <src/mat1e/nai.h>
#include <cmath>
#include <future>
#include <sstream>

using namespace bagel;
using namespace bagel::gpu;
using namespace std;

namespace {
Basis flatten(const vector<shared_ptr<const Atom>>& atoms) {
  Basis b;
  for (const auto& a : atoms)
    for (const auto& s : a->shells()) {
      const auto& exp = s->exponents();
      for (int i = 0; i < s->num_contracted(); ++i) {
        const auto r = s->contraction_ranges()[i];
        gpu::Shell g{{s->position(0), s->position(1), s->position(2)},
                     *min_element(exp.begin(), exp.end()),
                     s->angular_number(),
                     b.n,
                     int(b.primitives.size()),
                     r.second - r.first};
        b.shells.push_back(g);
        for (int j = r.first; j < r.second; ++j) b.primitives.push_back({exp[j], s->contractions()[i][j]});
        b.n += 2 * g.l + 1;
      }
    }
  return b;
}

void compare(const char* label, const Matrix& a, const Matrix& b) {
  Norms norms;
  if (a.ndim() != b.ndim() || a.mdim() != b.mdim()) throw logic_error("Mismatched reference dimensions");
  for (size_t i = 0; i < a.size(); ++i) norms.add(a.data()[i], b.data()[i]);
  norms.report(label);
}

// Reuse BAGEL's original two-center implementation without constructing its
// full AO x AO x auxiliary tensor.
struct ReferenceMetric : DFDist {
  ReferenceMetric(const Geometry& geom, bool invert) : DFDist(geom.nbasis(), geom.naux()) {
    vector<shared_ptr<const bagel::Shell>> shells;
    for (auto& atom : geom.aux_atoms()) shells.insert(shells.end(), atom->shells().begin(), atom->shells().end());
    compute_2index(shells, geom.overlap_thresh(), invert);
  }

  shared_ptr<const Matrix> inverse_half(double threshold) {
    Timer timer;
    data2_->inverse_half(threshold);
    data2_->localize();
    timer.tick_print("computing inverse");
    return data2_;
  }
};

// Local to this translation unit. No device state or configuration is
// serialized with a CPU RHF object.
class CudaRHF final : public RHF, private RHFBackend {
  unique_ptr<DFBackend> backend_;
  unique_ptr<ResidentSCF> resident_;
  unique_ptr<DeferredDF> deferred_;
  shared_ptr<Matrix> cas_metric_;
  bool verify_, pipeline_;
  vector<double> work_;
  vector<int> iwork_;

  struct Startup {
    CoreMatrices core;
    unique_ptr<ReferenceMetric> raw_metric;
    // Destroy the worker before the matrix it reads, including if the
    // base class throws while constructing the AO orthogonalizer.
    unique_ptr<DFBackend> early;
  };
  static Startup startup(const shared_ptr<const Geometry>&, const RHFOptions&);
  CudaRHF(shared_ptr<const PTree>, shared_ptr<const Geometry>, shared_ptr<const Reference>,
          const RHFOptions&, Startup);
  void diagonalize_local(Matrix&, VectorB&);
  void compute_resident(shared_ptr<const Matrix>* final_fock);
  void diagonalize(DistMatrix& a, VectorB& values) override {
#ifdef HAVE_SCALAPACK
    a.diagonalize(values);
#else
    diagonalize_local(a, values);
#endif
  }
  shared_ptr<const Matrix> fock(const Matrix&, const Matrix&, const MatView*, const Matrix*,
                                 shared_ptr<const Matrix>&) override;

 public:
  CudaRHF(shared_ptr<const PTree> hf, shared_ptr<const Geometry> geom, shared_ptr<const Reference> ref,
          const RHFOptions& options) : CudaRHF(hf, geom, ref, options, startup(geom, options)) {}
  shared_ptr<const Reference> conv_to_ref() const override {
    auto out = make_shared<Reference>(geom_, hcore_, coeff(), nocc(), 0,
                                      coeff_->mdim()-nocc(), vector<double>{energy_});
    out->set_eig(eig_);
    return out;
  }
  void compute() override { compute(nullptr); }
  void compute(shared_ptr<const Matrix>* final_fock) {
    if (resident_) compute_resident(final_fock);
    else compute_impl(this, final_fock);
    auto host = deferred_ ? deferred_->finish(bool(cas_metric_)) : nullptr;
    if (cas_metric_) {
      DeferredDF::publish(*geom_, make_shared<ResidentDF>(backend_->release_cas(), std::move(cas_metric_), host));
      cout << "  CUDA_CAS_HANDOFF host_ao=" << bool(host) << " device=1" << endl;
    }
  }
};

CudaRHF::CudaRHF(shared_ptr<const PTree> hf, shared_ptr<const Geometry> geom, shared_ptr<const Reference> ref,
                 const RHFOptions& options, Startup initial)
    : RHF(hf, geom, ref, initial.core), verify_(options.verify), pipeline_(options.df.pipeline) {
  auto cfg = options.df;
  const bool integrals = options.integrals, overlap_df = options.host == HostDF::Overlap;
  if (!dodf_ || do_grad_ || dofmm_ || geom->magnetism() || restart_ || restarted_)
    throw runtime_error("CUDA supports real DF-RHF single points only");
  if (max_iter_ < 1 || diis_size_ < 1 || !(thresh_scf_ > 0 && isfinite(thresh_scf_)))
    throw runtime_error("CUDA RHF requires positive maxiter, diis_size and SCF threshold");
  if (nocc_ <= 0 || nocc_ > (tildex_ ? tildex_->mdim() : geom->nbasis()) || (coeff_ && nocc_ > coeff_->mdim()))
    throw runtime_error("Invalid occupied space for CUDA RHF");
  // Include the still-unallocated host DF in the pipeline spill budget.
  const size_t n = geom->nbasis(), q = geom->naux();
  const size_t reserved = overlap_df ? sizeof(double) * q * (n*n + q) : 0;
  cfg.host_budget = thread_budget::available_extra_worker_bytes(reserved, 0);
  auto ao = flatten(geom->atoms()), aux = flatten(geom->aux_atoms());
  if (!geom->spherical() || !ao.n || !aux.n || ao.n != geom->nbasis() || aux.n != geom->naux())
    throw runtime_error("CUDA DF-RHF requires spherical primary and fitting bases");
  Timer t;
  const bool early_metric = bool(initial.early);
  if (early_metric) {
    initial.early->wait_for_prefetch();
    backend_ = std::move(initial.early);
  } else {
    backend_ = make_df_backend(cfg, ao, aux);
  }
  if (options.resident_scf) {
    if (coeff_) throw logic_error("Unexpected reference in resident RHF");
    resident_ = make_resident_scf(*backend_, n, n, nocc_, min(diis_size_, max_iter_),
                                   options.adaptive_scf, cfg.ozaki2);
  } else if (options.adaptive_scf) {
    cout << "  CUDA_SCF_PRECISION trials=0 reason=nonresident" << endl;
  }
  const bool device_metric = options.metric_inverse != MetricInverse::CPU;
  if (pipeline_ && !device_metric) backend_->prefetch();
  auto df = geom->df();
  // Delay host allocation until both the raw and whitened storage plans
  // are known. An otherwise unnecessary task queue can be very large.
  auto can_reuse = [&] {
    if (!overlap_df || options.cas_active <= 0) return false;
    int closed = options.cas_closed;
    if (options.guess_electrons > 0) {
      closed = nocc_ - options.guess_electrons/2;
      // The actual MO rank is only available after RHF. Never plan a
      // device layout larger than even the unreduced AO space.
      if (closed <= 0 || options.cas_active > int(n) - closed) return false;
    } else if (closed == -1) {
      closed = geom->num_count_ncore_only()/2;
    }
    return backend_->retain_for_cas(closed, options.cas_active);
  };
  auto defer = [&](shared_ptr<Matrix> inverse) {
    if (reserved > thread_budget::available_extra_worker_bytes(0, 0))
      throw runtime_error("Insufficient host memory for deferred CASSCF integrals");
    deferred_.reset(new DeferredDF(*geom, std::move(inverse)));
  };
  auto cpu_metric = [&]() -> shared_ptr<const Matrix> {
    if (df) return df->data2();
    if (initial.raw_metric) return initial.raw_metric->inverse_half(geom->overlap_thresh());
    return ReferenceMetric(*geom, true).data2();
  };
  shared_ptr<const Matrix> m;
  if (device_metric) {
    // Use the identical raw CPU matrix for comparisons. The CPU fallback
    // for a rank-deficient GPU metric applies only to the default CPU mode.
    if ((options.reference_metric || verify_) && !initial.raw_metric)
      initial.raw_metric.reset(new ReferenceMetric(*geom, false));
    if (verify_) {
      Matrix raw(aux.n, aux.n);
      backend_->metric(raw.data());
      compare("metric", raw, *initial.raw_metric->data2());
    }
    const double* raw = options.reference_metric ? initial.raw_metric->data2()->data() : nullptr;
    if (!early_metric) backend_->inverse_metric(raw, options.metric_inverse, geom->overlap_thresh());
    initial.raw_metric.reset();
    t.tick_print(early_metric ? "CUDA metric wait and SCF setup" : "CUDA metric inverse half");
    // Reuse the eigensolver workspace budget for the three-center panels.
    if (pipeline_) backend_->prefetch();
  } else if (integrals && options.reference_metric) {
    // Skip a redundant eigensolve on systems known to require the CPU projector.
    if (verify_) {
      Matrix raw(aux.n, aux.n);
      backend_->metric(raw.data());
      compare("metric", raw, *ReferenceMetric(*geom, false).data2());
    }
    m = cpu_metric();
    t.tick_print("CPU reference metric");
  } else if (integrals) {
    auto metric = make_shared<Matrix>(aux.n, aux.n);
    backend_->metric(metric->data());
    t.tick_print("CUDA Coulomb metric");
    if (verify_) compare("metric", *metric, *ReferenceMetric(*geom, false).data2());
    const bool full_rank = metric->inverse_half(geom->overlap_thresh());
    t.tick_print("CPU inverse half");
    // Last-bit differences in near-null eigenvectors can be amplified by
    // J^(-1/2). Use the same projector as CPU BAGEL when directions are lost.
    if (!full_rank) {
      cout << "  CUDA DF using BAGEL reference metric for rank-deficient fitting basis" << endl;
      m = cpu_metric();
      t.tick_print("CPU rank-deficient metric");
    } else
      m = metric;
  }
  if ((!integrals || verify_) && !df) throw logic_error("Missing CPU reference DF");
  if (overlap_df) {
    shared_ptr<Matrix> metric = const_pointer_cast<Matrix>(m);
    if (device_metric && !left_whitener_only(options.metric_inverse)) {
      metric = make_shared<Matrix>(q, q);
      backend_->download_metric(metric->data());
      metric->localize();
    }
    if (can_reuse()) {
      if (options.metric_inverse == MetricInverse::Spectral) {
        // The device triangle now represents W B. All CAS consumers,
        // including the independent active-space check, must use (W B, I).
        metric = make_shared<Matrix>(q, q);
        metric->unit();
      }
      if (options.keep_host_ao) defer(metric);
      cas_metric_ = std::move(metric);
    } else {
      if (options.cas_active > 0 && options.metric_inverse == MetricInverse::Spectral)
        cout << "  CUDA spectral CAS reuse unavailable, using separate host DF" << endl;
      defer(std::move(metric));
    }
  }
  auto prepare = [&] {
    const double* inverse = device_metric ? nullptr : (integrals ? m->data() : df->data2()->data());
    backend_->prepare(inverse, integrals ? nullptr : df->block(0)->data(),
                      integrals && verify_ ? df->block(0)->data() : nullptr);
  };
  if (deferred_) {
    if (backend_->has_raw_triangle())
      deferred_->try_import([&](double* raw) { return backend_->export_raw(raw); });
    deferred_->run(prepare);
  } else prepare();
  t.tick_print("CUDA 3-index and preparation");
}

void CudaRHF::compute_resident(shared_ptr<const Matrix>* final_fock) {
  Timer timer;
  // AtomicDensities itself uses the BAGEL thread resource pool. Complete
  // it before the remaining workers start deferred three-center tasks.
  AtomicDensities guess(geom_);
  int nmo = 0;
  auto launch = [&] {
    nmo = resident_->initialize(guess.data(), thresh_overlap_, hcore_->data(), overlap_->data());
  };
  if (deferred_) deferred_->run(launch);
  else launch();
  timer.tick_print("CUDA SCF startup");
  cout << indent << "=== RHF iteration (" << geom_->basisfile() << ") ===" << endl << endl;
  for (int iter = 0; iter < max_iter_; ++iter) {
    SCFStep step;
    auto evaluate = [&] { step = resident_->evaluate(geom_->nuclear_repulsion(), thresh_scf_); };
    if (deferred_) deferred_->run(evaluate);
    else evaluate();
    energy_ = step.energy;
    if (iter == 0) report_initial();
    cout << indent << setw(5) << iter << setw(20) << fixed << setprecision(8) << energy_ << "   "
         << setw(17) << step.residual << setw(15) << setprecision(2) << timer.tick() << endl;
    if (step.converged) {
      Matrix orbitals(geom_->nbasis(), nmo);
      auto density = make_shared<Matrix>(geom_->nbasis(), geom_->nbasis());
      resident_->download(orbitals.data(), eig().data(), density->data());
      if (final_fock) {
        auto fock = make_shared<Matrix>(geom_->nbasis(), geom_->nbasis());
        resident_->download_fock(fock->data());
        *final_fock = fock;
      }
      coeff_ = make_shared<const Coeff>(std::move(orbitals));
      cout << indent << "  * SCF iteration converged." << endl << endl;
      report_convergence(step.residual, iter + 1);
      finish_rhf(density);
      return;
    }
    if (iter + 1 < max_iter_) {
      if (deferred_) deferred_->run([&] { resident_->advance(lshift_); });
      else resident_->advance(lshift_);
    }
  }
  throw runtime_error("Accelerated RHF did not converge");
}

CudaRHF::Startup CudaRHF::startup(const shared_ptr<const Geometry>& geom, const RHFOptions& options) {
  if (!options.integrals) return {};
  Timer timer;
  if (!geom->spherical() || !geom->hcoreinfo()->standard() || geom->external() || geom->has_finite_nucleus() ||
      geom->magnetism())
    throw runtime_error("CUDA S,T,V require spherical AOs and a field-free point-nucleus Hamiltonian");
  vector<Nucleus> atoms;
  for (auto& a : geom->atoms()) {
    if (a->use_ecp_basis()) throw runtime_error("CUDA S,T,V do not support ECP");
    atoms.push_back({{a->position(0), a->position(1), a->position(2)}, a->atom_charge()});
  }
  auto ao = flatten(geom->atoms());
  if (ao.n != geom->nbasis() || ao.n > 46340) throw runtime_error("Invalid CUDA AO dimension");
  auto overlap = make_shared<Overlap>(geom, AllocateOnly{});
  auto core = make_shared<Hcore>(geom, AllocateOnly{});
  Matrix v(ao.n, ao.n);
  auto compute = [&] {
    one_electron(options.df.device, ao, atoms, overlap->data(), core->data(), v.data(), options.df.profile);
  };
  unique_ptr<ReferenceMetric> metric;
  // For smaller fitting bases the two-center work rarely covers the cost
  // of starting a separate CUDA worker.
  constexpr int min_overlap_aux = 2048;
  // Keep BAGEL and MPI calls on the caller. CUDA work can start early.
  if (options.df.pipeline && options.reference_metric && options.host == HostDF::None &&
      geom->naux() >= min_overlap_aux && !geom->df()) {
    auto gpu = std::async(std::launch::async, compute);
    metric.reset(new ReferenceMetric(*geom, false));
    gpu.get();
  } else {
    compute();
  }
  if (options.verify) {
    compare("S", *overlap, Overlap(geom));
    compare("T", *core, Kinetic(geom));
    compare("V", v, NAI(geom));
  }
  *core += v;
  timer.tick_print(metric ? "CUDA S, T, V + CPU 2-index" : "CUDA S, T and V");
  unique_ptr<DFBackend> early;
  if (metric && options.metric_inverse != MetricInverse::CPU) {
    auto cfg = options.df;
    cfg.host_budget = thread_budget::available_extra_worker_bytes(0, 0);
    const auto aux = flatten(geom->aux_atoms());
    if (aux.n != geom->naux()) throw runtime_error("Invalid CUDA fitting basis dimension");
    early = make_df_backend(cfg, ao, aux);
    early->inverse_metric(metric->data2()->data(), options.metric_inverse, geom->overlap_thresh(), true);
  }
  return {{overlap, core, options.resident_scf}, std::move(metric), std::move(early)};
}

// Keep BAGEL's original eigensolver for the ill-conditioned fitting metric.
extern "C" void dsyevd_(const char*, const char*, const int*, double*, const int*, double*, double*, const int*, int*,
                        const int*, int*);
void CudaRHF::diagonalize_local(Matrix& a, VectorB& eig) {
  if (!pipeline_) return a.diagonalize(eig);
  int n = a.ndim(), info = 0, lw = -1, li = -1, isize;
  double size;
  dsyevd_("V", "L", &n, a.data(), &n, eig.data(), &size, &lw, &isize, &li, &info);
  if (info || !(size >= 1 && size <= 2147483647) || isize < 1) throw runtime_error("Invalid DSYEVD workspace");
  lw = static_cast<int>(size);
  li = isize;
  work_.resize(lw);
  iwork_.resize(li);
  dsyevd_("V", "L", &n, a.data(), &n, eig.data(), work_.data(), &lw, iwork_.data(), &li, &info);
  if (info) throw runtime_error("CUDA RHF orbital DSYEVD failed");
}

shared_ptr<const Matrix> CudaRHF::fock(const Matrix& core, const Matrix& d, const MatView* occupied,
                                       const Matrix* overlap, shared_ptr<const Matrix>& residual) {
  const int n = core.ndim();
  int k = occupied ? occupied->mdim() : 0;
  const double scale = occupied ? 1.0 : 0.5;
  shared_ptr<Matrix> guess;
  if (!occupied) {
    // Match Fock<1>::fock_two_electron_part for the initial atomic guess.
    guess = d.copy();
    *guess *= -1.0;
    VectorB eig(n);
    diagonalize_local(*guess, eig);
    for (; k < n && eig[k] < -1e-8; ++k) {
      const double w = sqrt(-eig[k]);
      for (int i = 0; i < n; ++i) guess->element(i, k) *= w;
    }
  }
  if (!k) return core.copy();
  const double* c = occupied ? occupied->data() : guess->data();
  if (pipeline_) {
    auto out = make_shared<Matrix>(n, n);
    auto error = overlap ? make_shared<Matrix>(n, n) : nullptr;
    auto jk = [&] {
      backend_->fock(d.data(), c, k, scale, core.data(), overlap ? overlap->data() : nullptr,
                     out->data(), error ? error->data() : nullptr);
    };
    if (deferred_) deferred_->run(jk);
    else jk();
    residual = error;
    return out;
  }
  auto j = make_shared<Matrix>(n, n), x = make_shared<Matrix>(n, n);
  backend_->jk(d.data(), c, k, scale, j->data(), x->data());
  auto out = make_shared<Matrix>(core + *j - *x);
  out->fill_upper_conjg();
  if (verify_) {
    auto df = geom_->df();
    auto half = df->compute_half_transform(occupied ? *occupied : guess->slice(0, k))->apply_J();
    auto refj = occupied ? df->compute_Jop(half, make_shared<Matrix>(*Matrix(*occupied).transpose() * 2.0), true)
                         : df->compute_Jop(d.copy());
    auto refk = half->form_2index(half, scale);
    compare("J", *j, *refj);
    compare("K", *x, *refk);
    compare("F", *out, core + *refj - *refk);
    verify_ = false; // one comparison at the common initial density
  }
  return out;
}

}  // namespace

void Norms::report(const char* label) const {
  const double rel = 1e-11 * sqrt(max(a, b));
  const double target = max(rel, 1e-11);
  const bool finite = isfinite(diff) && isfinite(a) && isfinite(b);
  const bool pass = finite && sqrt(diff) <= target;
  ostringstream msg;
  msg << setprecision(17) << "  GPU_CHECK " << label << " error=" << sqrt(diff)
      << " target=" << target << " ratio=" << sqrt(diff)/target << " abs_fallback=" << (pass && sqrt(diff) > rel)
      << " failed=" << !pass;
  cout << msg.str() << endl;
  if (!finite) throw runtime_error("Nonfinite RHF operator comparison");
}

shared_ptr<const Reference> gpu::RHFJob::compute(shared_ptr<const PTree> input, shared_ptr<const Geometry> geom,
                                                 shared_ptr<const Reference> ref,
                                                 shared_ptr<const Matrix>* final_fock,
                                                 shared_ptr<const Matrix>* overlap) const {
  CudaRHF solver(input, geom, ref, *options_);
  solver.compute(final_fock);
  if (overlap) *overlap = solver.ao_overlap();
  return solver.conv_to_ref();
}
