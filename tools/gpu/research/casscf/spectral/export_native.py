#!/usr/bin/env python3
"""Generate a study driver for the original CPU A/B and GPU A/B,C/D DF maps.

Select the archived CPU A or GPU A input. GPU mode uses the same J and B
to export both GPU whiteners. The CPU C/D tensor is already in stability/.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'abcd'))
from generate import dispatch, replace

source = replace(dispatch(), '        cur_ref=abcd::prepare(cur_geom,itree);', r'''
        if (mpi__->size()!=1 || cur_geom->df() || itree->get<bool>("abcd_spectral"))
          throw runtime_error("Expected a single-rank ABCD A input");
        abcd::Fit fit(*cur_geom);
        auto save=[](const char* name,const double* data,size_t count) {
          ofstream f;
          f.exceptions(ios::badbit | ios::failbit);
          f.open(name,ios::binary);
          f.write(reinterpret_cast<const char*>(data),count*sizeof(double));
          f.close();
        };
        if (itree->get<bool>("casscf_opt.gpu.enabled",false)) {
          const size_t n=cur_geom->nbasis(), q=cur_geom->naux();
          vector<double> triangle(n*(n+1)/2*q);
          const double fraction=itree->get<double>("casscf_opt.gpu.memory_fraction");
          for (const bool spectral : {false,true}) {
            auto df=dynamic_pointer_cast<gpu::ResidentDF>(fit.device(cur_geom->overlap_thresh(),fraction,spectral));
            if (!df) throw runtime_error("Missing ABCD resident DF");
            auto lease=df->take();
            if (cudaMemcpy(triangle.data(),lease.raw,triangle.size()*sizeof(double),cudaMemcpyDeviceToHost)!=cudaSuccess)
              throw runtime_error("Cannot export the ABCD device triangle");
            save(spectral ? "gpu-CD.tri" : "gpu-AB.tri",triangle.data(),triangle.size());
          }
        } else {
          fit.host(cur_geom->overlap_thresh(),false);
          save("cpu-AB.bin",fit.block(0)->data(),fit.block(0)->size());
        }
        cout << "NATIVE_EXPORT ok" << endl;
        return;
''')
print('#include <cuda_runtime_api.h>\n'+source)
