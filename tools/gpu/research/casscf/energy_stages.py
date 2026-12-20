"""Generate synchronized stage probes for the energy benchmark, never for production."""
from pathlib import Path

from short_probe import ROOT, replace_once, solver


def cas_probe():
    s = '#include <cuda_runtime_api.h>\n' + solver()
    def insert(marker, code, before=False):
        nonlocal s
        s = replace_once(s, marker, code + '\n' + marker if before else marker + '\n' + code)

    insert('  casopt::CasMacroProfile casopt_prof;', '''
  auto stamp = []() {
    if (cudaDeviceSynchronize() != cudaSuccess) throw runtime_error("CAS benchmark sync");
    return casopt::now_sec();
  };
  double solve_sec=0., rdm_sec=0., natural_sec=0., hv_sec=0., schur_sec=0., residual_sec=0.;
  int schur_steps=0, projected_count=0, host_projection=0;''')
    start = s.index('    ++last_macro_iters;')
    end = s.index('  if (fci_) fci_->set_thresh(base_fci_thresh);', start)
    loop = s[start:end]
    for expr, name in [('fci_->compute();', 'solve'), ('fci_->compute_rdm12();', 'rdm'),
                       ('u_nat = run_trans_natorb();', 'natural')]:
        assert loop.count(expr) == 2, expr
        loop = loop.replace(expr, '{ const double t=stamp(); ' + expr + ' ' + name + '_sec+=stamp()-t; }')
    s = s[:start] + loop + s[end:]
    insert('      if (!projected) {', '      if (projected) ++projected_count; else ++host_projection;', True)
    insert('        const double tmic0 = casopt::now_sec();', '        const double begin_hv=stamp();')
    insert('        if (!any_ci_schur_pass && iter >= 1) {', '''
        const double end_hv=stamp();
        hv_sec += end_hv-begin_hv;
        auto finish_schur=[&]() {
          if (any_ci_schur_pass) { ++schur_steps; schur_sec+=stamp()-end_hv; }
        };''', True)
    insert('            schur_aborted = true;', '            finish_schur();')
    insert('        const double tmic1 = do_prof ? casopt::now_sec() : 0.0;\n        shared_ptr<RotFile> residual;',
           '        finish_schur();\n        const double begin_residual=stamp();', True)
    insert('        step_lambda = lambda;', '        residual_sec+=stamp()-begin_residual;')
    insert('    casopt_prof.macro_total = casopt::now_sec() - t_cas_all0;', '''
    cerr << setprecision(12) << "STAGE_CAS solve=" << solve_sec << " rdm=" << rdm_sec
         << " natural=" << natural_sec << " hv=" << hv_sec << " schur=" << schur_sec
         << " residual=" << residual_sec << " schur_steps=" << schur_steps
         << " projected=" << projected_count << " host_projection=" << host_projection << endl;''')
    return s


def rhf_probe():
    s = '#include <chrono>\n' + (ROOT / 'src/scf/hf/cuda/resident.cu').read_text()
    def insert(marker, code, before=False):
        nonlocal s
        s = replace_once(s, marker, code + '\n' + marker if before else marker + '\n' + code)

    insert('  SCFStep evaluate_density(double nuclear, double threshold) {', '''
  double stamp() const {
    check(cudaDeviceSynchronize());
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  double jk_sec=0., scalar_sec=0., diis_sec=0., rotate_sec=0., save_sec=0.;
  int evals=0;''', True)
    insert('  SCFStep evaluate_density(double nuclear, double threshold) {', '    ++evals; const double begin=stamp();')
    insert('    df.fock(d.p, trial ? temp.p : c.p, occ, 1., h.p, s.p, f, r, MatrixLocation::Device);',
           '    const double post=stamp(); jk_sec+=post-begin;')
    insert('    result.download(&step, 1);','    scalar_sec+=stamp()-post;')
    # Keep the retry rotation disjoint from the second Fock evaluation.
    s = replace_once(s, '''        exact_rotation();
        step = evaluate_density(nuclear, threshold);''', '''        const double retry_begin=stamp();
        exact_rotation();
        rotate_sec+=stamp()-retry_begin;
        step = evaluate_density(nuclear, threshold);''')
    insert('  void advance(double shift) override {','    const double begin=stamp(); double post;')
    for arg in ('focks', 'd'):
        insert(f'      rotate({arg}.p, shift);','      post=stamp(); diis_sec+=post-begin;', True)
    insert('    save_history();','    const double saved=stamp(); rotate_sec+=saved-post;', True)
    insert('    save_history();','    save_sec+=stamp()-saved;')
    insert('  void download(double* coefficients, double* eigenvalues, double* density) override {','''
    std::cerr << "STAGE_RHF fock=" << jk_sec << " summarize=" << scalar_sec
              << " diis=" << diis_sec << " rotate=" << rotate_sec
              << " save=" << save_sec << " evals=" << evals << std::endl;''')
    return s


def coefficient_probe():
    """Keep GPU integrals, replacing only the orbitals before the first CASCI."""
    marker = '  if (idata_->get<bool>("probe_initial", false)) {'
    return replace_once(solver(), marker, '''
  if (fci_ || !idata_->get_child_optional("_gpu"))
    throw runtime_error("Orbital replay requires a deferred GPU CASCI");
  {
    auto c = make_shared<Coeff>(*coeff_);
    ifstream input("cpu.bin", ios::binary);
    if (!input.read(reinterpret_cast<char*>(c->data()), c->size()*sizeof(double)) ||
        input.peek()!=char_traits<char>::eof())
      throw runtime_error("Unexpected CPU orbital file size");
    // initialize_fci reads the reference, later macrosteps read coeff_.
    ref_ = make_shared<Reference>(ref_->geom(), ref_->hcore(), c, ref_->nclosed(),
                                  ref_->nact(), ref_->nvirt(), ref_->energy());
    coeff_ = ref_->coeff();
    cerr << "RESTORED_COEFFICIENTS " << coeff_->size() << endl;
  }
''' + marker)


def metric_probe():
    """Hold whitening and final exchange precision fixed when switching the metric."""
    s = (ROOT / 'src/scf/hf/cuda/job.cc').read_text()
    return replace_once(s, """cfg.adaptive_reference = adaptive_scf && resident_scf && reference_metric &&
                           metric_inverse == MetricInverse::CPU;""",
                        """cfg.adaptive_reference = adaptive_scf && resident_scf &&
                           metric_inverse == MetricInverse::FP64;""")


if __name__ == '__main__':
    Path('probe.cc').write_text(cas_probe())
    Path('resident.cu').write_text(rhf_probe())
    Path('job.cc').write_text(metric_probe())
    Path('restore.cc').write_text(coefficient_probe())
