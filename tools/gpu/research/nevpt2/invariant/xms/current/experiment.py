"""Repeat XMS-CASPT2 CPU energy timings and export verified reference integrals."""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from time import perf_counter

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BAGEL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['I_MPI_FABRICS'] = 'shm'
os.environ['I_MPI_PIN'] = '0'

XMS = Path(__file__).resolve().parents[1]
ROOT = XMS.parents[5]
sys.path.insert(0, str(XMS))
from benchmark import export, field, parse_reference, parse_smith, reference, require, save, smith
import numpy as np
import pyscf

B2A = 0.52917721067  # src/util/constants.h
CASES = ('lih', 'water', 'h2co', 'h2co8')


def version(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()


def build_info(build):
    """Fail if a system BAGEL, CUDA or a stale source tree could enter the benchmark."""
    flags = (build / 'bagel_config.h').read_text()
    require(all(f'#define {k} ' in flags for k in
                ('COMPILE_SMITH', 'HAVE_MPI_H', 'HAVE_MKL_H', 'HAVE_OPENMP'))
            and not re.search(r'^#define .*CUDA', flags, re.M), 'CPU SMITH build required')
    text = (build / 'src/Makefile').read_text()
    require(Path(re.search(r'^top_srcdir = (.*)$', text, re.M)[1]).resolve() == ROOT, 'wrong source tree')
    require(not version('git', 'status', '--porcelain', '--', 'src'), 'src tree modified')
    names = (build / 'sources').read_text().splitlines()
    objects = [build / 'objs' / (name.replace('/', '_')+'.o') for name in names]
    so = build / 'libbagel.so'
    require(all(obj.stat().st_mtime_ns >= (ROOT / name).stat().st_mtime_ns
                for name, obj in zip(names, objects)) and
            len(objects) == len(list((build / 'objs').glob('*.o'))) > 600, 'stale or missing object')
    require(so.stat().st_mtime_ns >= max(o.stat().st_mtime_ns for o in objects), 'relink BAGEL')
    require(min(o.stat().st_mtime_ns for o in objects) >=
            max(f.stat().st_mtime_ns for f in (ROOT / 'src').rglob('*.h')), 'headers modified')
    for name, src in [('BAGEL', ROOT / 'src/main.cc'), ('xms_probe', XMS / 'xms_probe.cc')]:
        binary = build / name
        libs = version('ldd', str(binary))
        path = re.search(r'libbagel.so => (\S+)', libs)
        require(path and Path(path[1]).resolve() == so and 'not found' not in libs
                and 'libcuda' not in libs, 'wrong or missing dynamic libraries')
        require(binary.stat().st_mtime_ns >= max(so.stat().st_mtime_ns, src.stat().st_mtime_ns),
                'stale executable')
    loaded = sorted(set(re.findall(r'\b(lib(?:mkl|boost|mpi|iomp)[^ ]*\.so[\d.]*)\s+=>', libs)))
    return dict(head=version('git', 'rev-parse', '--short', 'HEAD'),
                last_src=version('git', 'log', '-1', '--format=%h %s', '--', 'src'),
                clean_src=True, translation_units=len(objects), loaded_libraries=loaded,
                bagel_version=re.search(r'^#define VERSION "([^"]+)"', flags, re.M)[1],
                wrapper=version('mpicxx', '-show').split()[0],
                compiler=version('mpicxx', '--version').splitlines()[0],
                flags=re.search(r'^CXXFLAGS = (.*)$', text, re.M)[1]+' -fPIC -DHAVE_CONFIG_H',
                cpu=re.search(r'^model name\s*:\s*(.*)$', Path('/proc/cpuinfo').read_text(), re.M)[1],
                affinity=sorted(os.sched_getaffinity(0)), threads=1, numpy=np.__version__,
                pyscf=pyscf.__version__, python=sys.version.split()[0])


def execute(folder, label, *cmd):
    path = folder / (label+'.log')
    with path.open('xb') as stream:
        start = perf_counter()
        ret = subprocess.run(cmd, cwd=folder, stdout=stream, stderr=subprocess.STDOUT)
        elapsed = perf_counter() - start
    log = path.read_text(errors='replace')
    require(not ret.returncode and 'EXCEPTION' not in log and 'Convergence not reached' not in log
            and 'using 1 threads per process' in log, f'check {path}')
    return log, elapsed


def energies(log):
    data = re.findall(r'^CASPT2_ENERGY_FULLPREC state=(\d+) E=(\S+)', log, re.M)
    require([k for k, e in data] == ['0', '1'], 'two XMS energy records required')
    e = np.array([float(x) for _, x in data])
    require(np.isfinite(e).all() and e[1] > e[0], 'invalid spectrum')
    return e


def check_spectrum(energy_rows):
    e = np.array(energy_rows)
    err = max(np.ptp(e, axis=0).max(), float(np.ptp(np.diff(e, axis=1))))
    require(err <= 1.e-9, 'energy or gap changed across runs')
    return float(err)


def prepare(folder, build, case, displacement=0.):
    folder.mkdir()
    job = reference(case)
    if displacement:
        require(case == 'lih', 'z displacement only for LiH')
        job['bagel'][0]['geometry'][1]['xyz'][2] += B2A*displacement
    save(folder / 'reference.json', job)
    save(folder / 'smith.json', smith())
    log, _ = execute(folder, 'reference', build / 'BAGEL', 'reference.json')
    report = parse_reference(log, case)
    mo, _ = execute(folder, 'export', build / 'xms_probe', 'ref', 'export')
    report.update(export(folder, mo, case))
    print(case, 'verified reference', displacement, report['cas_Eh'], folder / 'input.npz', flush=True)
    return report


def measure(folder, build, case, repeats):
    meta = prepare(folder, build, case)
    direct = dict(bagel=reference(case)['bagel'][:3]+[smith()['smith']])
    save(folder / 'integrated.json', direct)
    samples, spectra = [], []
    for rep in range(repeats):
        log, total = execute(folder, f'integrated.{rep}', build / 'BAGEL', 'integrated.json')
        parse_reference(log.split('METHOD: CASSCF')[0], case)
        require('METHOD: SMITH' in log and 'XMS-CASPT2 rotation matrix' in log and
                'SS-SR internal contraction' in log, 'unexpected direct run')
        profile = re.findall(r'^CASPT2_STATE state=(\d+) iters=(\d+) residual=(\S+) converged=(\d+) gpu_steps=(\d+)', log, re.M)
        require([row[0] for row in profile] == ['0', '1'] and
                all(gpu == '0' and converged == '1' and int(it) <= 200 and 0 <= float(r) < 1.e-10
                    for _, it, r, converged, gpu in profile), 'unconverged integrated job')
        direct_e = energies(log)
        probe, _ = execute(folder, f'xms.{rep}', build / 'xms_probe', 'ref', 'smith.json')
        pt = parse_smith(probe)
        pt['gap_Eh'] = float(np.diff(pt['energies_Eh'])[0])
        spectra.extend([direct_e, pt['energies_Eh']])
        mo, _ = execute(folder, f'mo.{rep}', build / 'xms_probe', 'ref', 'export')
        samples.append(dict(integrated_s=total, integrated_Eh=direct_e.tolist(), xms=pt,
                            dense_export_transform_s=float(field(mo, 'MO_EXPORT')[4])))
    report = dict(case=case, reference=meta, samples=samples, input=direct,
                  max_energy_or_gap_spread_Eh=check_spectrum(spectra),
                  median_s=dict(integrated=median(s['integrated_s'] for s in samples),
                                pt=median(s['xms']['seconds'] for s in samples),
                                dense_export_transform=median(s['dense_export_transform_s'] for s in samples)))
    print(case, report['median_s'], pt['energies_Eh'], pt['gap_Eh'], flush=True)
    save(folder / 'summary.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    build = args.build.resolve(strict=True)
    out = args.out.resolve()
    require(args.repeat > 0 and len(os.sched_getaffinity(0)) == 1, 'pin a CPU core and repeat at least once')
    os.environ['BAGEL_SHARE'] = str(ROOT / 'src/basis')
    meta = build_info(build)
    out.mkdir()
    save(out / 'build.json', meta)
    reports = [measure(out / name, build, name, args.repeat) for name in args.cases]
    save(out / 'energies.json', dict(build=meta, repeat=args.repeat, results=reports))
