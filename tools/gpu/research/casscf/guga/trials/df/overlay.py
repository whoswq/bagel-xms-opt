"""Use a dry-run CI footprint to choose the earlier DF panel under the same cap."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from overlay import CUDA, replace_once


def transform(code):
    marker = '  const size_t available=MemoryBudget{free,total}.remaining(fraction,device_traffic().live);'
    return '#include "trials/df/limits.h"\n'+replace_once(code, marker, r'''  const size_t live=device_traffic().live;
  const size_t cap=df_trial::cap(live+MemoryBudget{free,total}.remaining(fraction,live));
  const size_t available=cap>live ? cap-live : 0;
  const size_t extra=2*size_t(rows)*(n*(n+1)/2)*sizeof(double);
  const size_t df=SIZE_MAX-config.matrix_budget(SIZE_MAX);
  std::printf("  CI_DF_BUDGET cap=%zu live=%zu free=%zu ci=%zu df=%zu cache=%zu claim=%zu\n",
              cap,live,free,est,df,extra,df_trial::amount("BAGEL_TRIAL_CI_MIB"));
  if (est>available)
    throw runtime_error("Diagnostic budget cannot hold the base CI solve");''')


def backend():
    text = (CUDA / 'casscf.cu').read_text()
    impl = (CUDA / 'resident.cuh').read_text()
    impl = replace_once(impl, 'const size_t budget=MemoryBudget{free,total}.remaining(fraction,held)/sizeof(double);',
                        '''const size_t ceiling=df_trial::cap(held+MemoryBudget{free,total}.remaining(fraction,held));
    const size_t budget=ceiling>held ? (ceiling-held)/sizeof(double) : 0;''')
    impl = replace_once(impl, '    auto layout=plan::resident_layout(n,q,c,a,budget,use_ozaki);',
                       r'''    const size_t claim=df_trial::amount("BAGEL_TRIAL_CI_MIB")/sizeof(double);
    // Restrict only the speculative DF panel. Do not take the same
    // reservation twice from allocations made after the CI setup.
    const auto initial=plan::resident_layout(n,q,c,a,budget,use_ozaki);
    auto layout=initial;
    if (claim && budget>claim) {
      const auto small=plan::resident_layout(n,q,c,a,budget-claim,use_ozaki);
      if (small.batch && small.ozaki==initial.ozaki) layout=small;
    }
    std::printf("  DF_PANEL cap=%zu claim=%zu original=%d selected=%d source=%d original_bytes=%zu bytes=%zu\n",
                cap,claim*sizeof(double),initial.batch,layout.batch,layout.source_batch,
                initial.panel*sizeof(double),layout.panel*sizeof(double));''')
    return '#include "trials/df/limits.h"\n'+replace_once(
        text, '#include <src/multi/casscf/cuda/resident.cuh>', impl.replace('#pragma once', ''))


def median():
    text = (CUDA / 'casscf.cu').read_text()
    impl = (CUDA / 'resident.cuh').read_text()
    start = impl.index('    t0.record();', impl.index('  void calibrate(int device)'))
    end = impl.index('    if (ms>0) hw.bandwidth', start)
    impl = impl[:start] + r'''    check(cudaMemcpyAsync(lo.p,lx.p,bytes,cudaMemcpyDeviceToDevice));
    std::array<double,3> bursts;
    for (double& sample:bursts) {
      t0.record();
      for (int i=0;i<4;++i) check(cudaMemcpyAsync(lo.p,lx.p,bytes,cudaMemcpyDeviceToDevice));
      t1.record();
      check(cudaEventSynchronize(t1.t));
      sample=t1.since(t0);
    }
    std::printf("  CI_COPY bytes=%zu a_ms=%.7f b_ms=%.7f c_ms=%.7f\n",
                bytes,bursts[0],bursts[1],bursts[2]);
    std::sort(bursts.begin(),bursts.end());
    double ms=bursts[1];
''' + impl[end:]
    return replace_once(text, '#include <src/multi/casscf/cuda/resident.cuh>', impl.replace('#pragma once', ''))


if __name__ == '__main__':
    print(median() if sys.argv[1:] == ['median'] else backend())
