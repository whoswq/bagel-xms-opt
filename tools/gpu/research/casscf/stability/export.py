"""Export the exact spectral CPU integral fixture used at CASSCF endpoints C and D."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'abcd'))
from generate import dispatch, replace

source = replace(dispatch(), '        cur_ref=abcd::prepare(cur_geom,itree);', r'''
        if (mpi__->size()!=1 || cur_geom->df() || !itree->get<bool>("abcd_spectral"))
          throw runtime_error("Need deferred single-rank ABCD spectral setup");
        abcd::Fit fit(*cur_geom);
        fit.host(cur_geom->overlap_thresh(),true);
        Hcore h(cur_geom,cur_geom->hcoreinfo());
        Overlap s(cur_geom);
        auto save=[&](const char* name, const double* x, size_t count) {
          ofstream f;
          f.exceptions(ios::badbit | ios::failbit);
          f.open(name,ios::binary);
          f.write(reinterpret_cast<const char*>(x),count*sizeof(double));
          f.close();
        };
        const double enuc=cur_geom->nuclear_repulsion();
        save("enuc.bin",&enuc,1);
        save("S.bin",s.data(),s.size());
        save("H.bin",h.data(),h.size());
        save("L.bin",fit.block(0)->data(),fit.block(0)->size());
        cout << "STABILITY_EXPORT ok" << endl;
        return;
''')
print('#include <src/mat1e/hcore.h>\n'+source)
