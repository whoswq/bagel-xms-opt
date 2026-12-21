"""Build two study-only translation units. Production input handling is untouched."""
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[5]


def replace(s, key, value):
    if s.count(key) != 1:
        raise ValueError(f"Ambiguous ABCD source location: {key}")
    return s.replace(key, value)


def dispatch():
    cc = (ROOT / 'src/run_bagel.cc').read_text()
    key = '    if (title == "molecule") {'
    cc = replace(cc, key, key + r'''
      if (itree->get<bool>("abcd_defer",false)) {
        if (cur_geom || cur_ref || gpu_job) throw runtime_error("ABCD needs a fresh geometry");
        cur_geom=make_shared<Geometry>(itree,Geometry::DFSetup::Defer,
                                       thread_budget::available_extra_worker_bytes(0,0));
        return;
      }''')
    key = '      if (!export_guess && dodf && !cur_geom->df()'
    cc = replace(cc, key, r'''      if (title=="casscf" && itree->get_child_optional("abcd_mo")) {
        if (cur_ref) throw runtime_error("ABCD cannot replace a live RHF");
        cur_ref=abcd::prepare(cur_geom,itree);
      }
''' + key)
    return '#include "prepare.h"\n' + cc


def solver():
    cc = (ROOT / 'src/multi/casscf/cassecond.cc').read_text()
    key = '  const bool print_ci_all_iters = idata_->get<bool>("print_ci_all_iters", casopt_cfg.print_ci_all_iters);'
    cc = replace(cc, key, r'''  if (!fci_ || nstate_!=2 || !packed_df.ready || !external_rdm_.empty() ||
      (idata_->get_child_optional("_gpu") && (!packed_df.device || !gpu::active_ci() || !leased_df)))
    throw runtime_error("ABCD requires SA2, packed DF and the requested CI backend");
  // Dump in the CI basis, before the state-averaged natural-orbital rotation.
  auto dump = [&](string name) {
    const auto det=fci_->det();
    const auto states=fci_->civectors();
    if (!states || states->dvec().size()!=size_t(nstate_))
      throw runtime_error("ABCD needs determinant CI coefficients");
    if (name=="0") {
      for (const bool a : {true,false}) {
        ofstream f;
        f.exceptions(ios::badbit | ios::failbit);
        f.open(a ? "snapshots/alpha.txt" : "snapshots/beta.txt");
        for (const auto& bits : (a ? det->string_bits_a() : det->string_bits_b()))
          f << bits.to_ullong() << '\n';
        f.close();
      }
    }
    ofstream mo,ci;
    mo.exceptions(ios::badbit | ios::failbit);
    ci.exceptions(ios::badbit | ios::failbit);
    mo.open("snapshots/"+name+".mo",ios::binary);
    mo.write(reinterpret_cast<const char*>(coeff_->data()),size_t(coeff_->ndim())*nocc_*sizeof(double));
    mo.close();
    ci.open("snapshots/"+name+".ci",ios::binary);
    for (int i=0;i<nstate_;++i)
      ci.write(reinterpret_cast<const char*>(states->data(i)->data()),states->data(i)->size()*sizeof(double));
    ci.close();
  };
  ofstream initial;
  initial.exceptions(ios::badbit | ios::failbit);
  initial.open("initial.bin",ios::binary);
  initial.write(reinterpret_cast<const char*>(coeff_->data()),coeff_->size()*sizeof(double));
  initial.close();
''' + key)
    key = '      u_nat = run_trans_natorb();\n      fci_time.tick_print("FCI and RDMs");'
    cc = replace(cc, key, r'''      dump(to_string(iter));
      cerr << scientific << setprecision(17) << "ABCD_MACRO iter=" << iter << " radius=" << tr_radius
           << " energy0=" << fci_->energy(0) << " energy1=" << fci_->energy(1)
           << " gap=" << fci_->energy(1)-fci_->energy(0) << endl;
''' + key)
    key = '        coeff_ = tr_prev_coeff;'
    cc = replace(cc, key, r'''        cerr << "ABCD_REJECT iter=" << iter << " dE=" << dE << " rho=" << rho << endl;
''' + key)
    key = '    if (gradient < thresh_) {'
    cc = replace(cc, key, r'''    cerr << "ABCD_GRAD iter=" << iter << " rms=" << gradient
         << " ci=" << fci_->last_fci_max_rms() << " radius=" << tr_radius << endl;
''' + key)
    key = '        u_nat = run_trans_natorb();'
    cc = replace(cc, key, '        dump(to_string(iter)+"-audit");\n' + key)
    key = '        converged = true;'
    cc = replace(cc, key, key + r'''
        cerr << "CAS_FINAL " << iter << " " << gradient << " " << energy_[0]
             << " " << energy_[1] << endl;''')
    key = '        step_lambda = lambda;'
    cc = replace(cc, key, key + r'''
        cerr << "ABCD_MICRO iter=" << iter << " pass=" << solve_pass << " micro=" << miter
             << " radius=" << tr_radius << " rms=" << err << " lambda=" << lambda
             << " epsilon=" << epsilon << " step=" << stepsize << endl;''')
    key = '    prev_ah_step_norm = step_norm_now;'
    cc = replace(cc, key, key + r'''
    cerr << "ABCD_UPDATE iter=" << iter << " radius=" << tr_radius << " norm=" << step_norm_now
         << " max=" << step_max_now << " tr=" << final_use_tr_ah << " lambda=" << final_lambda << endl;''')
    key = '  // Explicitly release PackedWhitenedDF, CasMicroScratch & SymmetricAOTHCK before returning to CASPT2 / Z-CASSCF!'
    cc = replace(cc, key, r'''  if (converged) {
    dump("final");
    cerr << "ABCD_FINAL macro=" << last_macro_iters << " micro=" << casopt_prof.n_micro
         << " energy0=" << fci_->energy(0) << " energy1=" << fci_->energy(1)
         << " gap=" << fci_->energy(1)-fci_->energy(0) << endl;
  }
''' + key)
    return '#include <fstream>\n#include <iomanip>\n' + cc


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('unit', choices=('dispatch','solver'))
    print({'dispatch':dispatch,'solver':solver}[p.parse_args().unit]())
