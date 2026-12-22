"""One-state working set for a three-state implicit GUGA calculation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from overlay import generate, replace_once


def streamed():
    code = generate('graph').replace('GugaSigma', 'WideSigma')
    code = replace_once(code, '#include "graph.cuh"', '#include "graph.cuh"\n#include "wide/sigma.cuh"')
    code = replace_once(code, 'const size_t cells=2*size_t(sigma.rp)', 'const size_t cells=sigma.cache_cells()')
    code = replace_once(code, 'if (stride*states>sigma.panels.count)', 'if (stride>sigma.panels.count)')
    begin = code.index('    sigma.ordered(states,csf.p,ordered);')
    end = code.index('    ci_rdm::assemble<<<', begin)
    code = code[:begin] + '''    const double alpha=1.,zero=0.;
    for (int s=0;s<states;++s) {
      const double* c=csf.p+size_t(s)*rows;
      sigma.ordered(1,c,ordered);
      check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,p,1,rows,&alpha,
                        ordered,rows,c,rows,&zero,one.p+p*s,p));
      gram.apply(blas.h,p,p,rows,ordered,stride,ordered,stride,tmp.p+s*p*p,1);
    }
''' + code[end:]
    # Leave two GiB for short-lived graph, response, DF and library buffers.
    # Reserve all Davidson vectors, both U maps and host-visible outputs.
    begin = code.index('  // The implicit diagonal caches')
    end = code.index('  const size_t cap=size_t(total*fraction);', begin)
    code = code[:begin] + '''  if (n>14 || rows>(1<<22) || states>3 || ex.nnz>UINT_MAX) return {};
  const size_t p=n*(n+1)/2,m=rows,d=ndet,s=states;
  const size_t graph=4*(m*p+1)+5*ex.nnz+(p-n+9)*m+(1u<<20);
  const size_t panels=(2*m*p+m+1)*sizeof(double);
  const size_t maps=12*(compress.nnz+expand.nnz)+8*(m+d+2);
  const size_t solver=8*(m*(2*s*21+6*s+8)+d*s);
  const size_t est=(size_t(2)<<30)+graph+panels+maps+solver;
  std::printf("  WIDE_RESERVE need=%zu free=%zu live=%zu graph=%zu panels=%zu maps=%zu solver=%zu\\n",
      est,free,device_traffic().live,graph,panels,maps,solver);
''' + code[end:]
    code = replace_once(code, '    const auto apply=[&](const double* in,double* dst,int count,bool expansion=false) {',
                        '''    if (subspace>20) throw runtime_error("Davidson exceeds streamed workspace estimate");
    const auto apply=[&](const double* in,double* dst,int count,bool expansion=false) {''')
    return code


if __name__ == '__main__':
    print(streamed())
