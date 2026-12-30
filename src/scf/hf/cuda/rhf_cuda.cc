// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/scf/hf/cuda/job.h>
#include <src/scf/hf/cuda/options.h>
#include <src/scf/hf/cuda/resident.h>
#include <src/scf/atomicdensities.h>
#include <src/scf/hf/rhf.h>
#include <src/scf/hf/rohf.h>
#include <src/scf/hf/fock.h>
#include <src/scf/hf/rhf_backend.h>
#include <src/util/string_util.h>
#include <src/df/deferred_df.h>
#include <src/df/coulomb_metric.h>
#include <src/df/cuda/resident_df.h>
#include <src/mat1e/kinetic.h>
#include <src/mat1e/nai.h>
#include <cmath>
#include <sstream>
#include <type_traits>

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
};

SCF_base::CoreMatrices startup(const shared_ptr<const Geometry>&, const RHFOptions&);

// One DF store for the entire SCF solve, including the atomic guess.
// RHF and ROHF share the same DF handoff to CASSCF.
class CudaFock final : public RHFBackend, public OpenHFBackend {
  shared_ptr<const Geometry> geometry_;
  unique_ptr<DFBackend> backend_;
  unique_ptr<ResidentSCF> resident_;
  unique_ptr<DeferredDF> deferred_;
  shared_ptr<Matrix> cas_metric_;
  bool adc_handoff_ = false;
  bool verify_, pipeline_, verify_spin_;
  size_t jk_calls_ = 0;
  vector<double> work_;
  vector<int> iwork_;

  void diagonalize_local(Matrix&, VectorB&);
  void diagonalize(DistMatrix& a, VectorB& values) override {
#ifdef HAVE_SCALAPACK
    a.diagonalize(values);
#else
    diagonalize_local(a, values);
#endif
  }
  shared_ptr<const Matrix> fock(const Matrix&, const Matrix&, const MatView*, const Matrix*,
                                 shared_ptr<const Matrix>&) override;
  shared_ptr<const Matrix> atomic_fock(const Matrix& core, const Matrix& density) override {
    shared_ptr<const Matrix> unused;
    return fock(core, density, nullptr, nullptr, unused);
  }
  Focks spin_fock(const Matrix&, const Matrix&, const MatView&, const MatView&) override;
  size_t jk_calls() const override { return resident_ ? resident_->spin_calls() : jk_calls_; }

 public:
  CudaFock(shared_ptr<const Geometry>, const RHFOptions&, int occupied, int history, SpinOptions spin = {});
  ResidentSCF* resident() const { return resident_.get(); }
  DeferredDF* deferred() const { return deferred_.get(); }
  void finish() {
    auto host = deferred_ ? deferred_->finish(bool(cas_metric_)) : nullptr;
    if (cas_metric_) {
      DeferredDF::publish(*geometry_, make_shared<ResidentDF>(backend_->release_cas(), std::move(cas_metric_), host));
      cout << (adc_handoff_ ? "  CUDA_ADC_HANDOFF" : "  CUDA_CAS_HANDOFF")
           << " host_ao=" << bool(host) << " device=1" << endl;
    }
  }
};

class CudaRHF final : public RHF {
  CudaFock provider_;
  void compute_resident(shared_ptr<const Matrix>* final_fock);
  int checked_occupation(const RHFOptions& options) const;

 public:
  CudaRHF(shared_ptr<const PTree> hf, shared_ptr<const Geometry> geom, shared_ptr<const Reference> ref,
          const RHFOptions& options)
      : RHF(hf, geom, ref, startup(geom, options)),
        provider_(geom, options, checked_occupation(options), min(diis_size_, max_iter_)) {}
  shared_ptr<const Reference> conv_to_ref() const override {
    auto out = make_shared<Reference>(geom_, hcore_, coeff(), nocc(), 0,
                                      coeff_->mdim()-nocc(), vector<double>{energy_});
    out->set_eig(eig_);
    return out;
  }
  void compute() override { compute(nullptr); }
  void compute(shared_ptr<const Matrix>* final_fock) {
    if (provider_.resident()) compute_resident(final_fock);
    else compute_impl(&provider_, final_fock);
    provider_.finish();
  }
};

int CudaRHF::checked_occupation(const RHFOptions& options) const {
  if (!dodf_ || do_grad_ || dofmm_ || geom_->magnetism() || restart_ || restarted_)
    throw runtime_error("CUDA supports real DF-RHF single points only");
  if (max_iter_ < 1 || diis_size_ < 1 || !(thresh_scf_ > 0 && isfinite(thresh_scf_)))
    throw runtime_error("CUDA RHF requires positive maxiter, diis_size and SCF threshold");
  if (nocc_ <= 0 || nocc_ > (tildex_ ? tildex_->mdim() : geom_->nbasis()) || (coeff_ && nocc_ > coeff_->mdim()))
    throw runtime_error("Invalid occupied space for CUDA RHF");
  if (options.resident_scf && coeff_) throw logic_error("Unexpected reference in resident RHF");
  return nocc_;
}

CudaFock::CudaFock(shared_ptr<const Geometry> geom, const RHFOptions& options, int occupied, int history, SpinOptions spin)
    : geometry_(geom), verify_(options.verify), pipeline_(options.df.pipeline), verify_spin_(options.verify) {
  auto cfg = options.df;
  const bool integrals = options.integrals, overlap_df = options.host == HostDF::Overlap;
  // Include the still-unallocated host DF in the pipeline spill budget.
  const size_t n = geom->nbasis(), q = geom->naux();
  const size_t reserved = overlap_df ? sizeof(double) * q * (n*n + q) : 0;
  cfg.host_budget = thread_budget::available_extra_worker_bytes(reserved, 0);
  auto ao = flatten(geom->atoms()), aux = flatten(geom->aux_atoms());
  if (!geom->spherical() || !ao.n || !aux.n || ao.n != geom->nbasis() || aux.n != geom->naux())
    throw runtime_error("CUDA DF-HF requires spherical primary and fitting bases");
  Timer t;
  backend_ = make_df_backend(cfg, ao, aux);
  if (options.resident_scf) {
    resident_ = make_resident_scf(*backend_, n, n, occupied, history,
                                   cfg.setup_moduli, cfg.iteration_moduli, spin);
  }
  const bool device_metric = options.metric_inverse != MetricInverse::CPU;
  auto df = geom->df();
  // Delay host allocation until both the raw and whitened storage plans
  // are known. An otherwise unnecessary task queue can be very large.
  auto can_reuse = [&] {
    if (!overlap_df) return false;
    if (options.retain_adc_df) {
      // Use the unreduced AO rank as an upper bound on all MO dimensions.
      // MO factors and one row of each half-transform suffice. The ADC
      // driver rechecks free memory and chooses the actual row count.
      const size_t bytes=sizeof(double)*(n*n*q+2*n*q+n*n)+(size_t(8)<<20);
      adc_handoff_=backend_->retain_raw(bytes);
      return adc_handoff_;
    }
    if (options.cas_active <= 0) return false;
    int closed = options.cas_closed;
    if (options.guess_electrons > 0) {
      // occupied is the alpha count. All ROHF singly occupied orbitals
      // belong to the active space.
      closed = occupied - (options.guess_electrons + (spin.beta >= 0 ? occupied - spin.beta : 0))/2;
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
  shared_ptr<const Matrix> m;
  if (device_metric) {
    backend_->inverse_metric(nullptr, options.metric_inverse, geom->overlap_thresh());
    t.tick_print("CUDA metric inverse half");
    // Reuse the eigensolver workspace budget for the three-center panels.
    backend_->prefetch();
  } else if (integrals) {
    auto metric = make_shared<Matrix>(aux.n, aux.n);
    backend_->metric(metric->data());
    t.tick_print("CUDA Coulomb metric");
    if (verify_) compare("metric", *metric, *ReferenceMetric(*geom, false).data2());
    const bool full_rank = options.chol_svd ? host_chol_svd(*metric, geom->overlap_thresh(), "cuda")
                                           : metric->inverse_half(geom->overlap_thresh());
    t.tick_print("CPU inverse half");
    // Last-bit differences in near-null eigenvectors can be amplified by
    // J^(-1/2). Use the same projector as CPU BAGEL when directions are lost.
    if (!full_rank) {
      cout << "  CUDA DF using BAGEL reference metric for rank-deficient fitting basis" << endl;
      m = df ? df->data2() : ReferenceMetric(*geom, true).data2();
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
      if (left_whitener_only(options.metric_inverse)) {
        // The device triangle now represents W B. All CAS consumers,
        // including the independent active-space check, must use (W B, I).
        metric = make_shared<Matrix>(q, q);
        metric->unit();
      }
      if (options.keep_host_ao) defer(metric);
      cas_metric_ = std::move(metric);
    } else {
      if (options.cas_active > 0 && left_whitener_only(options.metric_inverse))
        cout << "  CUDA whitened CAS reuse unavailable, using separate host DF" << endl;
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
  auto* resident_ = provider_.resident();
  auto* deferred_ = provider_.deferred();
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

SCF_base::CoreMatrices startup(const shared_ptr<const Geometry>& geom, const RHFOptions& options) {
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
  one_electron(options.df.device, ao, atoms, overlap->data(), core->data(), v.data(), options.df.profile);
  if (options.verify) {
    compare("S", *overlap, Overlap(geom));
    compare("T", *core, Kinetic(geom));
    compare("V", v, NAI(geom));
  }
  *core += v;
  timer.tick_print("CUDA S, T and V");
  return {overlap, core, options.resident_scf};
}

// Keep BAGEL's original eigensolver for the ill-conditioned fitting metric.
extern "C" void dsyevd_(const char*, const char*, const int*, double*, const int*, double*, double*, const int*, int*,
                        const int*, int*);
void CudaFock::diagonalize_local(Matrix& a, VectorB& eig) {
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

shared_ptr<const Matrix> CudaFock::fock(const Matrix& core, const Matrix& d, const MatView* occupied,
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
    auto df = geometry_->df();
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

OpenHFBackend::Focks CudaFock::spin_fock(const Matrix& core, const Matrix& d,
                                         const MatView& alpha, const MatView& beta) {
  const int n = core.ndim();
  Matrix j(n, n), exchange(n, n);
  // D = C_a C_a^T + C_b C_b^T. Reuse J[D] and the exchange workspace
  // across spins without ever materializing a second copy of the DF basis.
  backend_->jk(d.data(), alpha.data(), alpha.mdim(), 1., j.data(), exchange.data());
  ++jk_calls_;
  auto fa = make_shared<Matrix>(core + j - exchange);
  fa->fill_upper_conjg();
  auto fb = make_shared<Matrix>(n, n);
  if (beta.mdim()) {
    backend_->jk(nullptr, beta.data(), beta.mdim(), 1., nullptr, exchange.data());
    ++jk_calls_;
    *fb = core + j - exchange;
  } else {
    *fb = core + j;
  }
  fb->fill_upper_conjg();
  if (verify_spin_) {
    const auto h = core.copy(), density = d.copy();
    compare("F_alpha", *fa, Fock<1>(geometry_, h, density, alpha));
    if (beta.mdim()) compare("F_beta", *fb, Fock<1>(geometry_, h, density, beta));
    verify_spin_ = false;
  }
  return {fa, fb};
}

template<class Solver>
class CudaOpenHF final : public Solver {
  const RHFOptions& options_;
  shared_ptr<const Reference> reference_;

  void export_reference(ResidentSCF& state, int m) {
    Matrix natural(this->geom_->nbasis(), m);
    vector<double> occ(m);
    state.natural_orbitals(natural.data(), occ.data());
    // Match UHF::natural_orbitals, which diagonalizes the negative density.
    const int rank = count_if(occ.begin(), occ.end(), [](double x) { return x < -1.e-10; });
    if (!rank || !all_of(occ.begin(), occ.end(), [](double x) { return isfinite(x); }))
      throw runtime_error("Invalid open-shell natural occupations");
    auto total = make_shared<RDM<1>>(rank), alpha = make_shared<RDM<1>>(rank), beta = make_shared<RDM<1>>(rank);
    for (int i = 0; i < rank; ++i) total->element(i,i) = -occ[i];
    state.download_rdms(rank, alpha->data(), beta->data());
    auto rdms = make_shared<VecRDM<1>>();
    rdms->emplace(0, total);
    rdms->emplace(1, alpha);
    rdms->emplace(2, beta);
    reference_ = this->make_reference(make_shared<const Coeff>(std::move(natural)), rank, rdms);
    cout << "  CUDA_OPEN_REFERENCE rank=" << rank << " natural=device rdm=device spin=device" << endl;
  }

 public:
  CudaOpenHF(shared_ptr<const PTree> input, shared_ptr<const Geometry> geom, const RHFOptions& options)
      : Solver(input, geom, nullptr, startup(geom, options)), options_(options) {
    if (this->max_iter_ < 1 || this->diis_size_ < 1 ||
        !(this->thresh_scf_ > 0 && isfinite(this->thresh_scf_)))
      throw runtime_error("CUDA open-shell HF requires positive maxiter, diis_size and SCF threshold");
    if (this->nocc_ <= 0 || this->nocc_ > (this->tildex_ ? this->tildex_->mdim() : geom->nbasis()) ||
        this->noccB_ < 0 || this->noccB_ > this->nocc_)
      throw runtime_error("Invalid occupied space for CUDA open-shell HF");
    if (input->get_child_optional("nspin") && input->get<int>("nspin") != this->nocc_ - this->noccB_)
      throw runtime_error("Use nopen to set the HF spin occupation difference, inconsistent nspin");
  }
  shared_ptr<const Reference> conv_to_ref() const override {
    return reference_ ? reference_ : Solver::conv_to_ref();
  }
  void compute() override { compute(nullptr); }
  void compute(shared_ptr<const Matrix>* final_fock) {
    constexpr bool restricted = is_same<Solver, ROHF>::value;
    const char* tag = restricted ? "ROHF" : "UHF";
    CudaFock provider(this->geom_, options_, this->nocc_, min(this->diis_size_, this->max_iter_),
                      {this->noccB_, restricted, this->diis_start_});
    auto* state = provider.resident();
    if (!state) {
      if constexpr (restricted) this->compute_impl(&provider, final_fock);
      else this->compute_impl(&provider);
      provider.finish();
      return;
    }
    Timer timer;
    const auto n = this->geom_->nbasis();
    const int m = state->initialize(AtomicDensities(this->geom_).data(), this->thresh_overlap_,
                                    this->hcore_->data(), this->overlap_->data());
    timer.tick_print("CUDA SCF startup");
    cout << this->indent << "=== " << tag << " iteration (" << this->geom_->basisfile() << ") ===" << endl;
    for (int iter = 0; iter < this->max_iter_; ++iter) {
      const auto step = state->evaluate(this->geom_->nuclear_repulsion(), this->thresh_scf_);
      this->energy_ = step.energy;
      cout << this->indent << setw(5) << iter << setw(20) << fixed << setprecision(8) << step.energy << "   "
           << setw(17) << step.residual << setw(15) << setprecision(2) << timer.tick() << endl;
      if (step.converged || iter + 1 == this->max_iter_) {
        Matrix ca(n, m), cb(n, m);
        auto d = make_shared<Matrix>(n, n);
        state->download(ca.data(), this->eig().data(), d->data());
        const auto spin_overlap = state->download_spin(cb.data(), this->eigB().data());
        this->coeff_ = make_shared<const Coeff>(std::move(ca));
        this->coeffB_ = make_shared<const Coeff>(std::move(cb));
        this->aodensity_ = d;
        this->finish_scf(tag, &provider, step.residual, iter + 1, spin_overlap);
        if (final_fock) {
          auto average = make_shared<Matrix>(n, n);
          state->download_fock(average->data());
          *final_fock = average;
        }
        export_reference(*state, m);
        provider.finish();
        return;
      }
      state->advance(0.);
    }
  }
};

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
  const auto method = to_lower(input->get<string>("title"));
  if (method == "rohf") {
    if (ref) throw runtime_error("CUDA ROHF requires an atomic initial guess");
    CudaOpenHF<ROHF> solver(input, geom, *options_);
    solver.compute(final_fock);
    if (overlap) *overlap = solver.ao_overlap();
    return solver.conv_to_ref();
  }
  if (method == "uhf") {
    if (ref || final_fock || overlap) throw runtime_error("CUDA open-shell HF requires an atomic initial guess");
    CudaOpenHF<UHF> solver(input, geom, *options_);
    solver.compute();
    return solver.conv_to_ref();
  }
  CudaRHF solver(input, geom, ref, *options_);
  solver.compute(final_fock);
  if (overlap) *overlap = solver.ao_overlap();
  return solver.conv_to_ref();
}
