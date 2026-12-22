"""Generate a private CASSecond with a checked CSF worker at each CI call."""
from pathlib import Path

source = Path(__file__).resolve().parents[6] / 'src/multi/casscf/cassecond.cc'
text = source.read_text()


def replace(old, new):
    global text
    if text.count(old) != 1:
        raise RuntimeError(f'Unexpected CASSecond source at {old}')
    text = text.replace(old,new)


start = 'void CASSecond::compute() {'
replace(start,start+r"""
  if (!idata_->get_child_optional("_gpu") || nstate_!=5 || nact_!=16 ||
      !external_rdm_.empty() || idata_->get<string>("ci_basis","")!="csf" ||
      idata_->get<string>("casscf_opt.optimizer_model","")!="orbital_ah" ||
      idata_->get<bool>("casscf_opt.orbital_extrapolation",false) ||
      idata_->get<bool>("casscf_opt.adaptive_fci_thresh",false) ||
      idata_->get<string>("optimizer","trah")!="trah")
    throw runtime_error("Unexpected continuous GPU CASSCF configuration");
  // Set after construction. Use the actual RHF/AVAS reference above,
  // and suppress the standard CI table load and final determinant solve.
  external_rdm_="worker";
  int last_accepted=-1, parent_ci=-1;
  vector<double> worker_energy(nstate_);
  double worker_rms=0.;
""")
old = r'''        if (iter != 0)
          throw runtime_error("\"external_rdm\" should be used with maxiter == 1");
        fci_->read_external_rdm12_av(external_rdm_);'''
replace(old,r'''        if (!packed_df.device || device_csf || !fci_exact_this_iter)
          throw runtime_error("Missing device integrals or strict CI");
        const string name="macro-"+std::to_string(iter);
        {
          const auto op=fci_->jop();
          const double core=geom_->nuclear_repulsion()+op->core_energy();
          const int p=nact_*(nact_+1)/2;
          ofstream out(name+".bin",ios::binary);
          out.exceptions(ios::badbit|ios::failbit);
          out.write(reinterpret_cast<const char*>(&core),8);
          out.write(reinterpret_cast<const char*>(op->mo1e_ptr()),p*8);
          out.write(reinterpret_cast<const char*>(op->mo2e_ptr()),p*p*8);
          out.close();
          OArchive ar(name);
          auto state=make_shared<const Reference>(geom_,coeff_,nclosed_,nact_,nvirt_);
          ar << state;
        }
        ostringstream cmd;
        cmd<<"python3 -B cycle.py "<<iter<<" "<<parent_ci<<" "
           <<scientific<<setprecision(17)<<eff_fci_thresh;
        std::printf("GUGA_BEGIN iter=%d parent=%d tol=%.12g\n",iter,parent_ci,eff_fci_thresh);
        std::fflush(stdout);
        if (std::system(cmd.str().c_str())!=0)
          throw runtime_error("GUGA worker rejected the CI result");
        ifstream data(name+"/energies.txt");
        if (!(data>>worker_rms) || !std::isfinite(worker_rms) ||
            worker_rms<0. || worker_rms>=eff_fci_thresh)
          throw runtime_error("Missing audited residual");
        for (auto& e:worker_energy)
          if (!(data>>e) || !std::isfinite(e)) throw runtime_error("Invalid CI energy");
        if (!std::is_sorted(worker_energy.begin(),worker_energy.end()))
          throw runtime_error("Unordered CI roots");
        fci_->read_external_rdm12_av(name+"/sa");''')
replace('    Matrix u_nat(nact_, nact_);', '''    const auto ci_orbitals=coeff_;
    Matrix u_nat(nact_, nact_);''')
replace('      energy_ = fci_->energy();\n      last_fci_rdm_sec', '''      energy_=worker_energy;
      last_fci_rdm_sec''')
replace('        coeff_ = tr_prev_coeff;', r'''        std::printf("GUGA_REJECT iter=%d energy=%.15f delta=%.12g\n",iter,energy_av(),dE);
        std::fflush(stdout);
        parent_ci=last_accepted;
        coeff_ = tr_prev_coeff;''')
replace('      tr_prev_coeff = make_shared<Coeff>(*coeff_);','      tr_prev_coeff = make_shared<Coeff>(*ci_orbitals);')
needle='    print_iteration(iter, energy_, gradient, timer.tick());\n    if (gradient < thresh_)'
replace(needle,r'''    if (!std::isfinite(gradient)) throw runtime_error("Nonfinite orbital gradient");
    last_accepted=parent_ci=iter;
    std::printf("GUGA_MACRO iter=%d energy=%.15f grad=%.15g ci=%.12g tr=%.12g seconds=%.6f\n",
        iter,energy_av(),gradient,worker_rms,tr_radius,casopt::now_sec()-t_macro_wall0);
    std::fflush(stdout);
'''+needle)
needle='\n    if (do_prof) casopt_prof.orbital_update += casopt::now_sec() - tupd0;'
replace(needle,r'''
    // Express the updated active orbitals in the transported gauge. No
    // extrapolation. Leave rotations between orbital spaces unchanged.
    auto next=make_shared<Coeff>(*coeff_);
    next->copy_block(0,nclosed_,coeff_->ndim(),nact_,coeff_->slice(nclosed_,nocc_) ^ u_nat);
    coeff_=next;
    std::printf("GUGA_UPDATE iter=%d norm=%.12g max=%.12g seconds=%.6f\n",
        iter,step_norm_now,step_max_now,casopt::now_sec()-t_macro_wall0);
    std::fflush(stdout);
'''+needle)
replace('  if (max_iter_ > 0 && !converged) {', '''  if (!converged) throw runtime_error("Continuous GPU CASSCF not converged");
  if (max_iter_ > 0 && !converged) {''')
replace('  if (fci_) fci_->set_thresh(base_fci_thresh);',r'''  if (converged) {
    std::printf("GUGA_CONVERGED iter=%d energy=%.15f seconds=%.6f\n",last_accepted,energy_av(),casopt::now_sec()-t_cas_all0);
    std::fflush(stdout);
  }
  if (fci_) fci_->set_thresh(base_fci_thresh);''')
print('#include <cstdlib>\n#include <cstdio>')
print(text)
