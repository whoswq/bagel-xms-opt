"""Generate benchmark-only BAGEL sources for CASSCF comparisons.

Compile the outputs in place of run_bagel.cc and cassecond.cc, respectively.
No change to production JSON handling. All modes start with the normal HF
specified by the molecule. For a controlled test, only the CAS backend changes.
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CUDA = ROOT / 'src/multi/casscf/cuda'


def replace_once(text, marker, value):
    if text.count(marker) != 1:
        raise ValueError(f'expected one occurrence of {marker!r}')
    return text.replace(marker, value)


def inline_cuda(source, header, replacement):
    """Inline an instrumented private header at its original inclusion point."""
    include = (CUDA / header).relative_to(ROOT).as_posix()
    return replace_once(source, f'#include <{include}>', replacement)


def backend(resident):
    return inline_cuda((CUDA / 'casscf.cu').read_text(), 'resident.cuh', resident)


def native_white():
    """Change only the initial CAS metric times raw DF. Retain layout and trial kernels."""
    source = (CUDA / 'resident.cuh').read_text()
    source = replace_once(source, '''#ifdef BAGEL_GEMMUL8
      if (ozaki && q<=65536)
        ops.whiten(blas.h,false,q,cols,lo.p,input,dst);
      else
#endif''', '      // Initial CAS whitening ablation: always use the cuBLAS DGEMM below.')
    marker = '      whiten(host,metric,host_copy);'
    source = replace_once(source, marker, marker + '\n      std::cout << "  PROBE_WHITE FP64" << std::endl;')
    return backend(source)


def packed_active():
    """Ablation: (M B) A instead of M (B A) in the orbital active half only."""
    source = (CUDA / 'df/active.cuh').read_text()
    source = replace_once(source,
        '    if (!closed_ready || prepared || size_t(q)*a*a>panel.count ||\n        !whiten_active_to(raw,metric,active_tail())) return false;',
        '''    if (!closed_ready || prepared || size_t(q)*a*a>panel.count) return false;
#ifdef BAGEL_GEMMUL8
    invalidate_reduction();
#endif
    trial.upload(active,size_t(n)*a);
    transform(a);
    check(cudaMemcpyAsync(active_tail(),lx.p,size_t(q)*a*n*sizeof(double),cudaMemcpyDeviceToDevice));
    std::cerr << "PROBE_ACTIVE packed" << std::endl;''')
    source = replace_once(source, '    trial.upload(active,size_t(n)*a);\n    const double one=1.,zero=0.;',
                          '    const double one=1.,zero=0.;')
    return backend(inline_cuda((CUDA / 'resident.cuh').read_text(), 'df/active.cuh', source))


def crt_switch():
    """Use one binary to compare the previous separate CRT route with auto-selection."""
    marker = '  if (mode==5)'
    schedule = replace_once((CUDA / 'df/schedule.cuh').read_text(), marker,
        '  if (mode>=4 && std::getenv("BAGEL_PROBE_SEPARATE_CRT")) return nullptr;\n' + marker)
    cas = inline_cuda((CUDA / 'resident.cuh').read_text(), 'df/schedule.cuh', schedule)
    return '#include <cstdlib>\n' + backend(cas)


def dispatch():
    source = (ROOT / 'src/run_bagel.cc').read_text()
    marker = '    gpu_job.reset(new gpu::RHFJob(*keys, *gpu_options));'
    source = replace_once(source, marker, """    for (const auto& block : *keys) {
      if (block->get<string>("probe_cas", "default") == "cpu" ||
          block->get<bool>("probe_white_check", false) || block->get_child_optional("probe_host_df")) {
        auto options = make_shared<PTree>(*gpu_options);
        options->put("reuse_cas_df", false);
        gpu_options = options;
      }
    }
""" + marker)
    marker = '      if (gpu_options) {\n        auto copy = make_shared<PTree>(*itree);'
    source = replace_once(source, marker, '''      if (auto replay = itree->get_child_optional("probe_replay_gpu")) {
        if (title != "casscf" || !cur_ref || gpu_options)
          throw runtime_error("probe_replay_gpu requires a loaded CASSCF reference");
        auto copy = make_shared<PTree>(*itree);
        copy->add_child("_gpu", make_shared<PTree>(*replay));
        method = copy;
      }
      const string probe = title == "casscf" ?
          itree->get<string>("probe_cas", "default") : "default";
      if (probe != "default" && (!gpu_options || (probe != "cpu" && probe != "native")))
        throw runtime_error("probe_cas requires the CUDA HF fixture and cpu or native");
      if (gpu_options && probe != "cpu") {
        auto copy = make_shared<PTree>(*itree);''')
    marker = '        copy->add_child("_gpu", make_shared<PTree>(*gpu_options));'
    return replace_once(source, marker, '''        auto options = make_shared<PTree>(*gpu_options);
        if (probe == "native") options->erase("ozaki2");
        copy->add_child("_gpu", options);''')


def checkpoints(source):
    """Optional first-macro diagnostics, kept out of the timing runs."""
    marker = '    ++last_macro_iters;'
    source = replace_once(source, marker, marker + r'''
    ofstream snapshot;
    if (iter == 0 && idata_->get<bool>("probe_dump", false)) {
      snapshot.exceptions(ios::failbit | ios::badbit);
      snapshot.open("macro0.bin", ios::binary);
    }
    auto dump = [&](const char* key, const double* ptr, size_t count) {
      snapshot << key << " " << count << "\n";
      snapshot.write(reinterpret_cast<const char*>(ptr), count * sizeof(double));
    };''')
    for marker, body in [
            ('      u_nat = run_trans_natorb();\n      fci_time.tick_print("FCI and RDMs");', '''
        const auto j = fci_->jop();
        const double e = j->core_energy();
        dump("coeff", coeff_->data(), coeff_->size());
        dump("core_energy", &e, 1);
        dump("core_fock", j->core_fock()->data(), j->core_fock()->size());
        dump("mo1e", j->mo1e_ptr(), j->sizeij());
        dump("mo2e", j->mo2e_ptr(), j->mo2e()->size());
        dump("rdm1", fci_->rdm1_av()->data(), nact_*nact_);
        dump("rdm2", fci_->rdm2_av()->data(), nact_*nact_*nact_*nact_);'''),
            ('    if (bfgs_active && gradient < bfgs_fallback_thresh) {', '''
        dump("natural", u_nat.data(), u_nat.size());
        dump("L_AA", macro_cache_ptr->L_AA.data(), macro_cache_ptr->L_AA.size());
        dump("active_fock", afockao->data(), afockao->size());
        dump("qxr", qxr_mat->data(), qxr_mat->size());
        dump("orbital_gradient", grad->data(), grad->size());
        dump("denom", denom->data(), denom->size());'''),
            ('    double step_norm_now=0.,step_max_now=0.;', '''
        dump("step", sol->data(), sol->size());'''),
            ('    const double macro_wall_sec = casopt::now_sec() - t_macro_wall0;', '''
        dump("updated_coeff", coeff_->data(), coeff_->size());''')]:
        source = replace_once(source, marker, '    if (snapshot.is_open()) {' + body + '\n    }\n' + marker)
    return '#include <fstream>\n' + source


def white_check(source):
    """Sample complete auxiliary columns of M B with binary128 dot products."""
    marker = '    packed_df.device = gpu::make_cas_df('
    source = replace_once(source, marker, '''    if (on_device && idata_->get<bool>("probe_white_check", false))
      packed_df.L_tri.resize(packed_df.m*packed_df.q);
''' + marker)
    source = replace_once(source, '        on_device ? df->data2()->data() : nullptr, nullptr,',
        '''        on_device ? df->data2()->data() : nullptr,
        on_device && !packed_df.L_tri.empty() ? packed_df.L_tri.data() : nullptr,''')
    marker = '  casopt::ScopedPackedDFGuard packed_df_guard'
    return replace_once(source, marker, r'''  if (idata_->get<bool>("probe_white_check", false)) {
#if defined(__FLT128_MANT_DIG__) && __FLT128_MANT_DIG__ == 113
    const int q = packed_df.q, n = packed_df.n;
    if (leased_df) throw runtime_error("probe_white_check requires gpu.reuse_cas_df=false");
    if (n < 24 || packed_df.L_tri.empty()) throw runtime_error("need at least 24 AOs and packed DF");
    const auto df = geom_->df();
    const double *raw = df->block(0)->data(), *metric = df->data2()->data();
    for (int j=0; j<24; ++j) {
      const int nu = (n-1)*(1+j/3)/8;
      const int mu = j%3==0 ? nu : j%3==1 ? nu-1 : nu/2;
      const double* b = raw + size_t(q)*(size_t(nu)*n+mu);
      const double* got = packed_df.L_tri.data() + size_t(q)*(size_t(nu)*(nu+1)/2+mu);
      double err=0., nr=0., ng=0.;
      #pragma omp parallel for reduction(+:err,nr,ng)
      for (int row=0; row<q; ++row) {
        __float128 dot=0;
        for (int k=0; k<q; ++k) dot += __float128(metric[row+size_t(k)*q])*b[k];
        const double ref=double(dot), delta=ref-got[row];
        nr+=ref*ref; ng+=got[row]*got[row]; err+=delta*delta;
      }
      ostringstream line;
      line << "PROBE_DF_SAMPLE " << mu << " " << nu << scientific << setprecision(17)
           << " " << sqrt(err) << " " << sqrt(max(nr,ng));
      cerr << line.str() << endl;
    }
#else
    throw runtime_error("probe_white_check requires host binary128");
#endif
  }
''' + marker)


def solver(trace=False):
    source = (ROOT / 'src/multi/casscf/cassecond.cc').read_text()
    marker = 'void CASSecond::compute() {'
    source = replace_once(source, marker, marker + r'''
  if (idata_->get<bool>("probe_initial", false)) {
    ofstream initial;
    initial.exceptions(ios::failbit | ios::badbit);
    initial.open("initial.bin", ios::binary);
    initial.write(reinterpret_cast<const char*>(coeff_->data()), coeff_->size()*sizeof(double));
    initial.close();
  }''')
    # Both controls defer the first CI until the CPU packed store exists.
    # The GPU control uploads that same host layout via the existing fallback.
    marker = '  bool on_device = false;'
    source = replace_once(source, marker, marker + '''
  const auto host_df = idata_->get<string>("probe_host_df", "");
  if (!host_df.empty()) {
    if ((host_df != "cpu" && host_df != "gpu") || !idata_->get_child_optional("_gpu") || fci_)
      throw runtime_error("probe_host_df requires cpu or gpu with deferred CI");
    if (leased_df) throw runtime_error("probe_host_df requires gpu.reuse_cas_df=false");
    cerr << "PROBE_HOST_DF " << host_df << endl;
  }''')
    marker = 'if (idata_->get_child_optional("_gpu") && size_t(q_df)'
    source = replace_once(source, marker, 'if (host_df.empty() && ' + marker[4:])
    marker = '  if (auto gpu_opt = idata_->get_child_optional("_gpu")) {'
    source = replace_once(source, marker, '''  if (!host_df.empty() && !packed_df.ready)
    throw runtime_error("CPU packed store unavailable");
  if (host_df != "cpu") {
''' + marker)
    marker = '  casopt::ScopedPackedDFGuard packed_df_guard'
    source = replace_once(source, '  }\n#endif\n' + marker, '  }\n  }\n#endif\n' + marker)
    source = replace_once(source, '  if (packed_df.device && !fci_) {',
                          '  if ((packed_df.device || host_df == "cpu") && !fci_) {')
    source = checkpoints(white_check(source))
    marker = '    const double macro_wall_sec = casopt::now_sec() - t_macro_wall0;'
    source = replace_once(source, marker, marker + r'''
    cerr << "MACRO_WALL " << iter << " " << setprecision(12) << macro_wall_sec << endl;''')
    if trace:
        source = '''#include <nvtx3/nvToolsExt.h>
namespace {
struct ShortRange {
  explicit ShortRange(const char* name) { nvtxRangePushA(name); }
  ~ShortRange() { nvtxRangePop(); }
};
}
''' + source
        for marker, label in [
                ('  casopt::CasMacroProfile casopt_prof;', 'solve'),
                ('  if (auto gpu_opt = idata_->get_child_optional("_gpu")) {', 'setup'),
                ('  if ((packed_df.device || host_df == "cpu") && !fci_) {', 'initial_ci'),
                ('    ++last_macro_iters;', 'macro'),
                ('    auto eval_fock_and_grad = [&]() {', 'fock'),
                ('    } else if (casopt_cfg.enabled && casopt_cfg.denominator == "exact_batched" && single_rank_df) {', 'denom'),
                ('      for (int miter = 0; miter != eff_micro_budget; ++miter) {', 'micro'),
                ('  // block diagonalize coeff_ in nclosed and nvirt', 'semi')]:
            source = replace_once(source, marker, marker +
                                  f'\n  ShortRange trace_{label}("cas/{label}");')
        marker = '      if (iter) fci_->update(coeff_);'
        source = replace_once(source, marker, '''      if (iter) {
        ShortRange trace_update("cas/update");
        fci_->update(coeff_);
      }''')
    marker = '        converged = true;'
    source = replace_once(source, marker, marker + r'''
        {
          ostringstream line;
          line << scientific << setprecision(17) << "CAS_FINAL " << iter << " " << gradient;
          for (double e : energy_) line << " " << e;
          cerr << line.str() << endl;
        }''')
    marker = '    eval_fock_and_grad();\n\n    // check gradient and break if converged (with strict exact-final FCI verification)\n    print_iteration(iter, energy_, gradient, timer.tick());'
    return '#include <iomanip>\n' + replace_once(source, marker, marker + r'''
    {
      ostringstream line;
      line << scientific << setprecision(17) << "STEP_RESULT " << iter;
      for (double e : energy_) line << " " << e;
      line << "\nSTEP_RMS " << iter << " " << gradient << " " << fci_->last_fci_max_rms();
      cerr << line.str() << endl;
    }''')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    units = dict(dispatch=dispatch, solver=solver, trace=lambda: solver(True),
                 native_white=native_white, packed_active=packed_active, crt_switch=crt_switch)
    parser.add_argument('unit', choices=units)
    args = parser.parse_args()
    print(units[args.unit]())
