"""Build private CI variants, leaving production objects untouched."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from short_probe import CUDA, replace_once


def paths():
    # Keep the production discovery, prefix scan and encounter order.
    # Change the source and destination edge records only.
    text = (CUDA / 'ci/matrix.cuh').read_text()
    code = text[text.index('template<bool Fill>'):text.index('// Read the diagonal')]
    for old, new in [
        ('void paths(int n,int pairs,Csr s,Plan dest)', 'void emit(int n,int pairs,Packed s,Target dest)'),
        ('const unsigned mid=s.col[k]%n;', 'const unsigned mid=s.col[k]&column_mask;'),
        ('(s.col[a]%n)', '(s.col[a]&column_mask)'),
        ('mid=s.col[k]%n,p=s.col[k]/n', 'mid=s.col[k]&column_mask,p=s.pair[k]'),
        ('dest.integral[q]=pairs*pairs+p;\n      dest.factor[q]=s.val[k]*.5;',
         'dest.store(q,pairs*pairs+p,s.col[k],1u<<18);'),
        ('j=active?col%n:UINT_MAX', 'j=active?(col&column_mask):UINT_MAX'),
        ('dest.integral[q]=p*pairs+col/n;\n        dest.factor[q]=s.val[k]*.5*s.val[a+t];',
         'dest.store(q,p*pairs+s.pair[a+t],s.col[k],col);'),
    ]:
        code = replace_once(code, old, new)
    return code


def generate(kind):
    ci = CUDA / 'ci'
    code = (ci / 'ci.cu').read_text()
    # Isolate the allocation peak while DeviceCI is alive. Restore the
    # cumulative high water mark before the normal CI report.
    code = replace_once(code, '  CasCiGram gram;', '''  CasCiGram gram;
  size_t previous_peak=0;''')
    code = replace_once(code, '    check(cublasCreate(&blas.h));', '''    previous_peak=device_traffic().peak;
    device_traffic().peak=device_traffic().live;
    check(cublasCreate(&blas.h));''')
    code = replace_once(code, '  ~DeviceCI() override {', '''  ~DeviceCI() override {
    std::cout<<"  CI_MEMORY before_peak="<<previous_peak
             <<" during_peak="<<device_traffic().peak<<std::endl;
    device_traffic().peak=std::max(previous_peak,device_traffic().peak);''')
    if kind == 'auto':
        return code
    if kind == 'implicit':
        tuning = (Path(__file__).resolve().parents[1] / 'checks/ci_diagnostics.h').read_text()
        tuning = replace_once(tuning, '    return t;', '''    t.matrix=CiTuning::Matrix::implicit;
    return t;''')
        return replace_once(code, '#include "ci_diagnostics.h"', tuning.replace('#pragma once', ''))
    if kind not in ('graph', 'packed', 'pair', 'fast', 'split', 'guard', 'verify'):
        raise ValueError('Choose auto, implicit, graph, packed, pair, fast, split, guard, or verify')
    code = replace_once(code, '#include "sigma.cuh"', '#include "sigma.cuh"\n#include "graph.cuh"')
    # Private Schur variants bind to a single operator. Keep the original
    # batched budget and disable production dispatch in this diagnostic.
    begin = code.index('  const size_t streamed=plan::streamed_bytes')
    end = code.index('#else', begin)
    code = code[:begin] + '''  if (est>available) return {};
  return std::make_unique<DeviceCI<>>(n,rows,ndet,states,offsets,columns,values,ex,compress,expand,
                                       config.matrix_budget(available-est),config);
''' + code[end:]
    code = replace_once(code, 'template<class Operator=CasCiSigma>', 'template<class Operator=GugaSigma>')
    schur = (ci / 'schur.cuh').read_text().replace('CasCiSigma&', 'GugaSigma&')
    code = replace_once(code, '#include "schur.cuh"', schur)
    # Use the trace on the first CSF, not the determinant dimension
    # (the latter cannot distinguish particles from holes).
    code = replace_once(code, '    sigma.setup(m,n*(n+1)/2,states,off,col,val,budget,config);', '''
    double trace=0.;
    for (int i=0;i<n;++i) {
      const int r=(i*n+i)*rows;
      for (auto j=ex.offsets[r];j<ex.offsets[r+1];++j)
        if (!ex.columns[j]) trace+=ex.values[j];
    }
    sigma.setup_graph(n,int(std::lround(trace)),m,states,ex.nnz,budget,config);
    std::cout<<"  GUGA_GRAPH rows="<<rows<<" edges="<<ex.nnz<<" bytes="<<sigma.graph.bytes
             <<" coefficients="<<sigma.graph.lut.count<<std::endl;''')
    code = replace_once(code, '    first.upload(rows*n*n,ex);', '')
    code = replace_once(code, '    first.apply(states,rows,csf.p,ordered);',
                        '    sigma.ordered(states,csf.p,ordered);')
    # Dense assembly requires the original floating-point horizontal CSR.
    code = replace_once(code, 'sigma.matrix.nnz || !ci_plan.prefer_spectrum',
                        'sigma.graph.links.p || sigma.matrix.nnz || !ci_plan.prefer_spectrum')
    if kind in ('fast', 'split', 'guard', 'verify'):
        code = code.replace('GugaSigma', 'FastSigma')
        code = replace_once(code, '#include "graph.cuh"',
                            '#include "graph.cuh"\n#include "index_trial.cuh"\n#include "live.cuh"')
    if kind in ('guard', 'verify'):
        code = '#include "oz_gram.cuh"\n' + code
        code = replace_once(code, '#include "gram.cuh"', '#include "gram.cuh"\n#include "guard.cuh"')
        code = replace_once(code, '  size_t previous_peak=0;', '  size_t previous_peak=0;\n  GuardedGram guarded;')
        code = replace_once(code, '    gram.apply(blas.h,p,p,rows,ordered,stride,ordered,stride,tmp.p,states);',
                            '    guarded.apply(gram,blas.h,p,rows,ordered,tmp.p,states,' +
                            ('true' if kind == 'verify' else 'false') + ');')
    if kind == 'split':
        code = replace_once(code, '#include "gram.cuh"', '#include "gram.cuh"\n#include "split.cuh"')
        code = replace_once(code, '  size_t previous_peak=0;', '  size_t previous_peak=0;\n  SplitRdm split;')
        code = replace_once(code, '    gram.hardware=config.device;',
                            '    split.left.hardware=split.right.hardware=gram.hardware=config.device;')
        begin = code.index('    sigma.ordered(states,csf.p,ordered);')
        end = code.index('    }\n    ci_rdm::assemble<<<', begin)
        code = (code[:begin] +
                '    split.apply(blas.h,sigma,states,csf.p,one.p,tmp.p);\n' + code[end:])
    if kind in ('packed', 'pair'):
        code = code.replace('GugaSigma', 'PackedSigma')
        code = replace_once(code, '#include "graph.cuh"', '#include "graph.cuh"\n#include "explicit.cuh"')
    if kind == 'packed':
        # First prototype. The current two-lane experiment is named pair.
        code = '#define GUGA_ORIGINAL_ASSEMBLY\n' + code
    return '#include <cub/device/device_scan.cuh>\n#include "paths.h"\n' + code


if __name__ == '__main__':
    print(paths() if sys.argv[1] == 'paths' else generate(sys.argv[1]))
