"""Generate a benchmark-only CASSecond translation unit for deterministic replay."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from short_probe import ROOT, replace_once

s = (ROOT/'src/multi/casscf/cassecond.cc').read_text()
marker = '    packed_df.device = gpu::make_cas_df('
s = replace_once(s, marker, '    if (on_device) packed_df.L_tri.resize(packed_df.m*packed_df.q);\n' + marker)
s = replace_once(s, 'on_device ? df->data2()->data() : nullptr, nullptr,',
                 'on_device ? df->data2()->data() : nullptr, packed_df.L_tri.data(),')
s = replace_once(s, 'macro_cache.L_CA, macro_cache.L_AC};', 'macro_cache.L_CA, macro_cache.L_AC, true};')
# Capture needs host trial vectors before the AO transformations.
s = replace_once(s, 'const bool resident_ah=device', 'const bool resident_ah=false && device')
needle = '          sigma = macro_cache.eval_hess_trial_common('
i = s.index(needle, s.index('} else if (use_fast_hess_eff) {', s.index('for (int miter = 0; miter != eff_micro_budget')))
capture = r'''
          if (iter == 0 && miter < 8 && solve_pass == 0) {
            const int n = macro_cache.n, a = macro_cache.a, c = macro_cache.c;
            ofstream out("trial.bin", ios::binary | (miter ? ios::app : ios::trunc));
            out.exceptions(ios::failbit | ios::badbit);
            auto write = [&](const double* p, size_t size) {
              out.write(reinterpret_cast<const char*>(p), size * sizeof(double));
            };
            if (!miter) {
              int shape[] = {macro_cache.q, n, c, a};
              out.write(reinterpret_cast<const char*>(shape), sizeof(shape));
              write(packed_df.L_tri.data(), packed_df.L_tri.size());
              macro_cache.ensure_host_closed();
              macro_cache.ensure_host_active();
              write(macro_cache.LC, size_t(macro_cache.q)*c*n);
              for (auto* buf : {&macro_cache.LA,&macro_cache.L_CC,&macro_cache.L_CA,&macro_cache.L_AC})
                write(buf->data(),buf->size());
            }
            const MatView vcoeff = coeff_->slice(c+a,c+a+macro_cache.v);
            const Matrix tc = vcoeff * *trot->vc_mat() + coeff_->slice(c,c+a) * *trot->ca_mat()->transpose();
            const Matrix ta = vcoeff * *trot->va_mat() - coeff_->slice(0,c) * *trot->ca_mat();
            write(tc.data(),size_t(n)*c);
            write(ta.data(),size_t(n)*a);
            if (miter==7) {
              write(macro_cache.rdm1.data(),size_t(a)*a);
              write(macro_cache.rdm2.data(),macro_cache.rdm2.size());
              write(macro_cache.L_AA_G.data(),macro_cache.L_AA_G.size());
            }
          }
'''
print('#include <fstream>\n'+s[:i]+capture+s[i:])
