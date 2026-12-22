"""Build a private multi-operator probe sharing the existing CI and Schur kernels."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from overlay import CUDA, generate, replace_once


def packed():
    text = (Path(__file__).resolve().parents[1] / 'explicit.cuh').read_text()
    text = replace_once(text, 'cfg.fits(rows,pairs,roots,paths,0,budget)',
                        'choice::fits(rows,pairs,roots,paths,0,width,budget)')
    text = replace_once(text, 'budget<dict || !cfg.fits(rows,pairs,roots,paths,size.x,budget-dict)',
                        '!choice::fits(rows,pairs,roots,paths,size.x,width,budget)')
    text = replace_once(text, 'budget-dict-cfg.matrix_bytes(rows,roots,paths,size.x)',
                        'budget-choice::packed_bytes(rows,roots,paths,size.x,width)')
    return replace_once(text, '#pragma once', '')


def solver(code):
    start = code.index('template<class Operator=')
    end = code.index('\n#endif\n\nstd::unique_ptr<CasCI>', start)
    return code[start:end]


def combined():
    # Schur calls the concrete operator statically. Specialize both classes
    # together to avoid accidentally using the native CSR on a graph.
    main = generate('auto')
    schur = (CUDA / 'ci/schur.cuh').read_text()
    start = schur.index('struct CasCISchurImpl final')
    definitions = []
    for kind, op, tag in [('pair', 'PackedSigma', 'Packed'), ('split', 'FastSigma', 'Indexed')]:
        definition = schur[start:].replace('CasCiSigma&', op + '&') + '\n' + solver(generate(kind))
        definitions.append(definition.replace('CasCISchurImpl', tag+'Schur').replace('DeviceCI', tag+'CI'))
    main = replace_once(main, solver(main), solver(main) + '\n' + '\n'.join(definitions))
    main = replace_once(main, '#include "sigma.cuh"', '''#include "sigma.cuh"
#include "graph.cuh"
#include "index_trial.cuh"
#include "live.cuh"
''' + packed())
    main = replace_once(main, '#include "gram.cuh"', '#include "gram.cuh"\n#include "split.cuh"')
    main = '''#include <cub/device/device_scan.cuh>
#include "choice/plan.h"
#include "paths.h"
#include <cstdlib>
''' + main
    begin = main.index('  const size_t streamed=plan::streamed_bytes')
    end = main.index('#else', begin)
    return main[:begin] + r'''  const size_t links=offsets[size_t(rows)*n*(n+1)/2];
  size_t limit=SIZE_MAX;
  if (const char* arg=std::getenv("BAGEL_GUGA_CI_MIB")) {
    const std::string input(arg);
    if (input.empty() || input.find_first_not_of("0123456789")!=std::string::npos ||
        std::stoull(input)>(SIZE_MAX>>20)) throw runtime_error("Invalid CI budget");
    limit=std::stoull(input)<<20;
  }
  const size_t live=device_traffic().live;
  const size_t cap=live+available;
  const size_t room=choice::available(free,cap,live,config,limit);
  cudaDeviceProp hw{};
  int device;
  check(cudaGetDevice(&device));
  check(cudaGetDeviceProperties(&hw,device));
  const size_t shared=hw.warpSize==32 && hw.major>=7 ?
      std::max(hw.sharedMemPerBlockOptin,hw.sharedMemPerBlock) : 0;
  double trace=0.;
  if (n<=12 && rows<=(1<<18) && states<=8) {
    for (int i=0;i<n;++i) {
      const int r=(i*n+i)*rows;
      for (auto j=ex.offsets[r];j<ex.offsets[r+1];++j)
        if (!ex.columns[j]) trace+=ex.values[j];
    }
  }
  const int ne=trace>=0. && trace<=12. && trace==std::round(trace) ? int(trace) : -1;
  const auto d=choice::choose(config,n,ne,rows,states,links,ex.nnz,est,room,shared);
  std::printf("  CSF_ROUTE mode=%d ao=%d aux=%d occupied=%d n=%d ne=%d rows=%d roots=%d "
              "free=%zu cap=%zu live=%zu reserve_df=%zu limit=%zu room=%zu native=%zu reserve=%zu budget=%zu\n",
              int(d.route),config.ao,config.aux,config.occupied,n,ne,rows,states,free,cap,live,
              SIZE_MAX-config.matrix_budget(SIZE_MAX),limit,room,est,d.reserve,d.budget);
  switch (d.route) {
''' + ''.join(f'''    case choice::Route::{kind}:
      return std::unique_ptr<CasCI>(new {cls}<>(n,rows,ndet,states,offsets,columns,values,
                                              ex,compress,expand,d.budget,config));
''' for kind, cls in [('native', 'DeviceCI'), ('pair', 'PackedCI'), ('split', 'IndexedCI')]) + '''
    default: return {};
  }
''' + main[end:]


if __name__ == '__main__':
    code = combined()
    if sys.argv[1:] == ['limited']:
        # Same CI ceiling, but leave the native operator's own automatic
        # matrix decision intact for the constrained-budget control.
        code = replace_once(code, '  const auto d=choice::choose(config,n,ne,rows,states,links,ex.nnz,est,room,shared);',
                            '''  const auto d=est<=room ?
      choice::Decision{choice::Route::native,est,room-est} : choice::Decision{};''')
    elif sys.argv[1:] not in ([], ['choice']):
        raise ValueError('Expected choice or limited')
    print(code)
