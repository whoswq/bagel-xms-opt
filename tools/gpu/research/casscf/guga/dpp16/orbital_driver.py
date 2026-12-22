"""Emit a private external-RDM driver. Keep the exact active-orbital gauge."""
from pathlib import Path

here = Path(__file__).resolve().parent
source = here.parents[5]/'src/multi/casscf/cassecond.cc'
text = source.read_text()
start = 'void CASSecond::compute() {'
finish = '    if (restart_cas_) {'
assert text.count(start) == text.count(finish) == 1
text = text.replace(start,start + r"""
  const bool export_seed=idata_->get<bool>("dpp_export",false);
  if ((!export_seed && (external_rdm_.empty() || !restart_cas_)) ||
      max_iter_!=1 || !idata_->get_child_optional("_gpu") ||
      idata_->get<bool>("casscf_opt.orbital_extrapolation",false))
    throw runtime_error("Only a single GPU step with an external density is supported");
  // Reloaded coefficients and the GPU DF store must point to the same
  // Geometry. Verify the integral packet on both sides of the handoff.
  if (!export_seed) ref_=make_shared<Reference>(geom_,coeff_,nclosed_,nact_,nvirt_);
  auto dump_active = [&](const char* name) {
    const auto op=fci_->jop();
    const double core=geom_->nuclear_repulsion()+op->core_energy();
    const int p=nact_*(nact_+1)/2;
    ofstream stream(name,ios::binary);
    stream.exceptions(ios::failbit|ios::badbit);
    stream.write(reinterpret_cast<const char*>(&core),8);
    stream.write(reinterpret_cast<const char*>(op->mo1e_ptr()),8*p);
    stream.write(reinterpret_cast<const char*>(op->mo2e_ptr()),8*p*p);
  };
""")
init = '  if (packed_df.device && fci_ && device_csf) {'
assert text.count(init)==1
text = text.replace(init, r"""
  if (export_seed) {
    if (!packed_df.device || !fci_ || device_csf)
      throw runtime_error("Invalid active integral export setup");
    dump_active("active.bin");
    OArchive ar("ref");
    auto seed=make_shared<const Reference>(geom_,coeff_,nclosed_,nact_,nvirt_);
    ar << seed;
    throw Termination("GPU active integral export complete");
  }
""" + init)
needle = '        fci_->read_external_rdm12_av(external_rdm_);'
assert text.count(needle) == 1
text = text.replace(needle,'        dump_active("before.bin");\n'+needle)
text = text.replace(finish,r"""
    // The active-active rotation that diagonalizes D is a gauge choice.
    // Undo it on the new orbitals so old CSF coefficients remain a useful
    // guess. Do not undo the actual closed/active/virtual optimization.
    if (!packed_df.device) throw runtime_error("No resident GPU DF");
    auto next=make_shared<Coeff>(*coeff_);
    next->copy_block(0,nclosed_,coeff_->ndim(),nact_,coeff_->slice(nclosed_,nocc_) ^ u_nat);
    {
      OArchive archive("next");
      auto advanced=make_shared<const Reference>(geom_,next,nclosed_,nact_,nvirt_);
      archive << advanced;
    }
    fci_->update(next);
    dump_active("next.bin");
    std::printf("DPP_STEP gradient_rms=%.15g step_norm=%.15g step_max=%.15g predicted=%.15g\n",
                gradient,step_norm_now,step_max_now,final_dm);
""" + finish)
print('#include <src/util/exception.h>')
print(text)
