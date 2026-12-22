"""Link a same-process comparison to package_gpu's freshly built objects."""
import argparse
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'xms/current'))
from package_gpu import ROOT, cxx_settings, run, save

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('build', 'cases', 'bundle', 'cuda', 'runtime', 'out'):
        p.add_argument('--' + key, type=lambda s: Path(s).resolve(), required=True)
    args = p.parse_args()
    cxx, libs = cxx_settings(args.build)
    work = args.bundle
    objs = sorted((set(work.glob('*.cc.o')) | set(work.glob('*.cu.o'))))
    if len(objs) != 16 or not (work / 'cpu.a').exists():
        raise RuntimeError('expected 7 host and 9 device objects and cpu.a from package_gpu.py')
    args.out.mkdir()
    out = args.out
    nvlibraries = ['-L' + str(args.runtime / s / 'lib') for s in ('cuda_runtime', 'cublas', 'cusolver')]
    run(
        *cxx,
        '-I' + str(args.cuda / 'include'),
        '-shared',
        '-s',
        '-Wl,--gc-sections',
        '-Wl,-z,defs',
        '-o',
        out / 'batch.so',
        HERE / 'batch.cc',
        *objs,
        work / 'cpu.a',
        *nvlibraries,
        '-l:libcudart.so.12',
        '-l:libcublas.so.12',
        '-l:libcusolver.so.11',
        *libs
    )
    (out / 'basis').mkdir()
    for basis in ('cc-pvdz', 'cc-pvdz-jkfit', 'svp-jkfit'):
        shutil.copy2(ROOT / 'src/basis' / (basis + '.json'), out / 'basis')
    for name in ('lih', 'water', 'h2co', 'h2co8'):
        job = json.loads((args.cases / name / 'integrated.json').read_text())
        job['bagel'][-1] = json.loads((work / 'package' / name / 'gpu-csf.json').read_text())['smith']
        save(out / (name + '.json'), job)
