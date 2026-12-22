"""Fresh CPU timings for the shared contraction on previously validated inputs."""

import argparse
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys

import numpy as np

from benchmark import require, save


def worker(path, phase_check):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import dyall

    with np.load(path, allow_pickle=False) as data:
        inputs = dict(data)
    archived = inputs.pop('cas_energies')
    opts = dict(device='cpu', contraction='shared', max_dim=5000, s=100., eta=1.e-4)
    result = dyall.solve(**inputs, **opts)
    require(result['contraction'] == 'shared' and
            np.allclose(np.linalg.eigvalsh(result['h0']), archived, atol=1.e-9, rtol=0),
            'unexpected model or contraction')
    report = dict(cas_Eh=archived.tolist(), energies_Eh=result['energies'].tolist(),
                  gap_Eh=float(np.diff(result['energies'])[0]), abs_h01_Eh=float(abs(result['heff'][0, 1])),
                  model_residual=float(result['residual']), largest_external_block=result['largest_external_block'],
                  seconds=result['seconds'], peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if phase_check:
        # Exclude this second call from the benchmark.
        phase = np.diag([1., -1.])
        inputs['ci'] = inputs['ci'] @ phase
        flipped = dyall.solve(**inputs, **opts)
        err = np.linalg.norm(phase @ flipped['heff'] @ phase - result['heff'])
        require(err <= 1.e-12, 'CI phase covariance failure')
        report['phase_check_frobenius_Eh'] = float(err)
    print(json.dumps(report, allow_nan=False))


def compare(folder, case, baseline, repeat):
    runs = []
    for i in range(repeat):
        flag = '--worker' if i else '--worker-phase'
        cmd = [sys.executable, '-B', __file__, flag, folder / 'input.npz']
        runs.append(json.loads(subprocess.check_output(cmd)))
    values = np.array([r['energies_Eh'] + [r['gap_Eh']] for r in runs])
    require(np.ptp(values, axis=0).max() <= 1.e-9 and np.min(values[:, 2]) > 0, 'unstable energies')
    shared = dict(runs[0])
    require(np.allclose(shared['cas_Eh'], baseline['reference']['cas_Eh'], rtol=0, atol=1.e-9),
            'input and saved full results have different CAS references')
    shared['seconds'] = [r['seconds'] for r in runs]
    shared['peak_rss_KiB'] = max(r['peak_rss_KiB'] for r in runs)
    require(min(shared['seconds']) > 0, 'invalid timing')
    solver = median(shared['seconds'])
    mo = median(baseline['transform_s'])
    xms = baseline['xms_median_s'] if case == 'h2co8' else baseline['median_s']['xms']
    full = baseline['dyall']
    delta = np.asarray(shared['energies_Eh']) - full['energies_Eh']
    print(case, 'shared seconds', solver, 'estimated shared/XMS', (solver+mo)/xms,
          'energy deltas (Eh)', delta, 'gap delta (Eh)', shared['gap_Eh']-full['gap_Eh'], flush=True)
    return dict(case=case, shared=shared, shared_median_s=solver,
                shared_minus_full_Eh=delta.tolist(), gap_difference_Eh=shared['gap_Eh']-full['gap_Eh'],
                old_mo_median_s=mo, old_xms_median_s=xms,
                estimated_shared_with_mo_s=solver+mo, estimated_shared_over_xms=(solver+mo)/xms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main', type=Path, required=True, help='benchmark.py output directory')
    parser.add_argument('--large', type=Path, required=True, help='h2co8.py output directory')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=7)
    args = parser.parse_args()
    require(args.repeat > 0 and not args.out.exists(), 'expected positive repeat count and new output')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BAGEL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    small = json.loads((args.main / 'benchmark.json').read_text())
    large = json.loads((args.large / 'results.json').read_text())
    affinity = sorted(os.sched_getaffinity(0))
    require(affinity == small['metadata']['affinity'] == large['affinity'], 'use the baseline CPU affinity')
    results = [compare(args.main / b['case'], b['case'], b, args.repeat) for b in small['results']]
    results.append(compare(args.large, 'h2co8', large, args.repeat))
    save(args.out, dict(cpu_threads=1, affinity=affinity, repeat=args.repeat, max_dim=5000,
                        s=100., eta=1.e-4, results=results))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] in ('--worker', '--worker-phase'):
        worker(Path(sys.argv[2]), sys.argv[1] == '--worker-phase')
    else:
        main()
