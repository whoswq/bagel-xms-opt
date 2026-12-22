"""Bounded, one-shot CAS(8,8) scaling diagnostic, separate from the main table."""

import argparse
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys

import numpy as np

from benchmark import export, field, parse_reference, parse_smith, reference, require, run, save, smith


def solve_once(folder):
    # Linux address space cap is stricter than an RSS cap. This process only
    # runs the Dyall calculation, including Python and numerical libraries.
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = 5_000_000_000
    if hard != resource.RLIM_INFINITY:
        cap = min(hard, cap)
    resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import dyall

    with np.load(folder / 'input.npz', allow_pickle=False) as arrays:
        inputs = dict(arrays)
    cas = inputs.pop('cas_energies')
    out = dyall.solve(**inputs, max_dim=5000, s=100., device='cpu')
    require(np.allclose(np.linalg.eigvalsh(out['h0']), cas, rtol=0, atol=1.e-9),
            'Dyall model energies do not match BAGEL')
    result = dict(max_dim=5000, s=out['s'], energies_Eh=out['energies'].tolist(),
                  gap_Eh=float(np.diff(out['energies'])[0]), abs_h01_Eh=float(abs(out['heff'][0, 1])),
                  model_residual=float(out['residual']), damped_fraction=out['damped_fraction'],
                  seconds=out['seconds'], peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(folder / 'dyall.json', result)


def prepare(folder, bagel, probe):
    folder.mkdir(parents=True)
    save(folder / 'reference.json', reference('h2co8'))
    save(folder / 'smith.json', smith())
    text = run(folder, 'reference', bagel, 'reference.json')
    meta = parse_reference(text, 'h2co8')
    for i in range(3):
        mo = run(folder, f'mo.{i}', probe, 'ref', 'export')
        if i == 0:
            meta.update(export(folder, mo, 'h2co8'))
            save(folder / 'metadata.json', meta)
        parse_smith(run(folder, f'xms.{i}', probe, 'ref', 'smith.json'))


def summarize(folder):
    def load(name):
        return json.loads((folder / name).read_text())

    xms = [parse_smith((folder / f'xms.{i}.log').read_text()) for i in range(3)]
    times = [float(field((folder / f'mo.{i}.log').read_text(), 'MO_EXPORT')[4]) for i in range(3)]
    energies = np.array([r['energies_Eh'] for r in xms])
    gaps = np.diff(energies, axis=1)
    require(max(np.ptp(energies, axis=0).max(), np.ptp(gaps)) <= 1.e-9, 'unstable XMS repeats')
    solver = load('dyall.json')
    delta = np.asarray(solver['energies_Eh']) - energies[0]
    result = dict(input=load('reference.json'), smith=load('smith.json'), reference=load('metadata.json'),
                  cpu_threads=1, affinity=sorted(os.sched_getaffinity(0)), xms=xms, transform_s=times,
                  xms_median_s=median(r['seconds'] for r in xms), xms_gap_Eh=float(gaps[0, 0]),
                  dyall=solver, dyall_with_transform_s=solver['seconds']+times[0],
                  dyall_minus_xms_Eh=delta.tolist(), gap_difference_Eh=float(delta[1]-delta[0]))
    save(folder / 'results.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bagel', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BAGEL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    prepare(args.out, args.bagel.resolve(strict=True), args.probe.resolve(strict=True))
    subprocess.run([sys.executable, '-B', __file__, '--dyall', args.out], check=True, timeout=60)
    summarize(args.out)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--dyall':
        solve_once(Path(sys.argv[2]))
    else:
        main()
