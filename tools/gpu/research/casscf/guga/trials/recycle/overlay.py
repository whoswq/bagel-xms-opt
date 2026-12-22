"""Add transported search directions to the private single-operator probe."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CI = HERE.parents[6] / 'src/multi/casscf/cuda/ci'


def once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f'Expected one insertion site for {old!r}')
    return code.replace(old, new)


def davidson():
    code = (CI / 'davidson.cuh').read_text()
    anchor = '  int ritz_size=-1;'
    code = once(code, anchor, anchor + '\n' + (HERE / 'history.cuh').read_text())
    code = once(code, '    int offset=0,count=states;\n    const int limit=level',
                '''    int offset=0,count=states+restore(blas,n,states,cap,route.split);
    const size_t prior_restarts=restarts;
    const int limit=level''')
    # Save only after the original independent fresh Hc audit passed.
    code = once(code, '      vectors.download(host_roots,size_t(states)*n);',
                '''      if (restarts==prior_restarts && !mixed)
        remember(blas,n,states,iterations,ndet,tolerance);
      vectors.download(host_roots,size_t(states)*n);''')
    # select_plan can overwrite products in a timing trial.
    code = once(code, '    const auto route=select_plan(gemm,level,n,states,cap);',
                '''    if (saved && saved<=states && products.count>=size_t(n)*saved)
      check(cudaMemcpyAsync(basis.p+block,products.p,size_t(n)*saved*sizeof(double),cudaMemcpyDeviceToDevice));
    else
      saved=0;
    const auto route=select_plan(gemm,level,n,states,cap);
    if (!route.incremental) { saved=0; gauged=false; }''')
    return code


def transform(code: str) -> str:
    code = once(code, '#include "davidson.cuh"', davidson())
    # Rotate the retained directions with the very same exact Givens
    # factors and phase as the next guess. Reuse the temporary map buffer.
    begin = code.index('    const int steps=n*(n-1)/2;', code.index('  bool transport('))
    end = code.index('    ci_rdm::download_columns(det,vectors,ndet,states);', begin)
    rotations = code[begin:end]
    code = code[:begin] + '''    auto rotate_panel=[&](int width) {
''' + ''.join('  ' + line for line in rotations.replace('states', 'width').splitlines(True)) + '''    };
    rotate_panel(states);
''' + code[end:]
    code = once(code, '    if (status<=0) return status==0;', '''    if (status<0) { dav.saved=0; dav.gauged=false; return false; }
    if (dav.saved) dav.gauged=true;
    if (status==0) return true;''')
    code = once(code, '    ++transports;', '''    if (dav.saved) {
      to_det.apply(dav.saved,rows,dav.products.p,det.p);
      rotate_panel(dav.saved);
      to_csf.apply(dav.saved,ndet,det.p,dav.products.p);
      check(cudaGetLastError());
      dav.carried+=dav.saved;
    }
    ++transports;''')
    code = once(code, '  ~DeviceCI() override {', '''  ~DeviceCI() override {
    std::cout<<"  DAV_RECYCLE stored="<<dav.stored<<" carried="<<dav.carried
             <<" blocks="<<dav.accepted<<" reused="<<dav.reused
             <<" discarded="<<dav.discarded<<std::endl;''')
    return code


if __name__ == '__main__':
    sys.path.insert(0, str(HERE.parents[1]))
    from overlay import generate
    print(transform(generate(sys.argv[1])))
