"""Re-evaluate the actual Davidson selector with a single hardware input changed."""
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

SOURCE = r'''
#include <src/multi/casscf/cuda/ci/plan.h>
#include <iostream>
using namespace bagel::gpu::plan;

int main() {
  Hardware h;
  DavidsonTrial t;
  int n,r,cap;
  double gram,rot,other;
  while (std::cin >> n >> r >> cap >> h.bandwidth >> h.fp64 >> h.launch_us
                  >> t.blas_gram >> t.split_gram >> t.blas_rotate >> t.fused_rotate
                  >> gram >> rot >> other) {
    t.gram_ok = gram<=1.e-12;
    t.rotate_ok = rot<=1.e-12;
    for (double bandwidth : {h.bandwidth,other}) {
      h.bandwidth=bandwidth;
      std::cout << (choose_davidson(h,n,r,cap,t).incremental ? "incremental" : "generalized") << ' ';
    }
    std::cout << '\n';
  }
  return std::cin.eof() ? 0 : 1;
}
'''


def samples(db, variant, case):
    runs = db[variant][case]['runs']
    return [(k, v) for k,v in runs.items() if '-gpu-' in k]


def replay(db, case):
    baseline = samples(db, 'split-strict', case)
    warmed = samples(db, 'median-strict', case)
    other = median(float(r['CUDA_CAS_DEVICE']['copy_GBs']) for _,r in warmed)
    inputs = []
    for _, run in baseline + warmed:
        hw, plan = run['CUDA_CAS_DEVICE'], run['CUDA_CI_PLAN']
        row = [plan[k] for k in ('rows','roots','capacity')]
        row.extend(hw[k] for k in ('copy_GBs','fp64_GFLOPs','launch_us'))
        row.extend(plan[k] for k in ('gram_us','split_us','rotate_us','fused_us','gram_error','rotation_error'))
        inputs.append(' '.join(row+[str(other)])+'\n')
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / 'selector'
        root = Path(__file__).resolve().parents[7]
        subprocess.run(['c++','-std=c++17','-O2','-I',root,'-x','c++','-','-o',binary],
                       input=SOURCE, text=True, check=True)
        lines = subprocess.check_output([binary], input=''.join(inputs), text=True).splitlines()
    print('sample GB/s observed recalculated_at_GB/s', other)
    for i, ((k,run),line) in enumerate(zip(baseline+warmed,lines,strict=True)):
        observed, alternate = line.split()
        if run['CUDA_CI_PLAN']['solver'] != observed:
            raise ValueError('Logged timings cannot reproduce the measured selector')
        print('base' if i<len(baseline) else 'warm', k, run['CUDA_CAS_DEVICE']['copy_GBs'], observed, alternate)


if __name__ == '__main__':
    replay(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2])
