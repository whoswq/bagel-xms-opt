"""Repeated fixed-archive CASCI(10,10) CPU comparison, one process for each stage."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys

import numpy as np
from benchmark import field, parse_smith, require, run, save, smith


def paired(args):
    folder = args.input.resolve(strict=True)
    probe = args.probe.resolve(strict=True)
    script = Path(__file__).resolve().parents[1] / 'large.py'
    require(len(os.sched_getaffinity(0)) == 1, 'pin to a single CPU')
    require(json.loads((folder/'smith.json').read_text()) == smith(), 'unexpected XMS options')
    with np.load(folder/'input.npz') as data:
        require(data['ci'].shape == (63504, 2) and int(data['nact']) == 10, 'unexpected CAS')
    args.out.mkdir(parents=True)
    for name in ('ref.archive', 'smith.json', 'input.npz'):
        (args.out/name).symlink_to(folder/name)
    rows = []
    for j in range(args.repeat):
        x = parse_smith(run(args.out, f'xms.{j}', probe, 'ref', 'smith.json'))
        transform = run(args.out, f'mo.{j}', probe, 'ref', 'export')
        t = float(field(transform, 'MO_EXPORT')[4])
        report = f'shared.{j}.json'
        run(args.out, f'shared.{j}', sys.executable, '-B', script, 'input.npz', '--output', report)
        result = json.loads((args.out/report).read_text())
        row = dict(xms=x, transform_s=t, shared_s=result['first_s'],
                   shared_with_mo_s=t+result['first_s'], shared=result['first'],
                   rss_KiB=result['process_rss_KiB'])
        print(j, x['seconds'], t, result['first_s'], flush=True)
        rows.append(row)
    for method in ('shared', 'xms'):
        e = np.array([r[method]['energies_Eh'] for r in rows])
        require(max(np.ptp(e, axis=0).max(), np.ptp(np.diff(e, axis=1))) < 1.e-9,
                'unstable energies or gaps')
    xms = median(r['xms']['seconds'] for r in rows)
    total = median(r['shared_with_mo_s'] for r in rows)
    save(args.out/'results.json', dict(cpu_threads=1, affinity=sorted(os.sched_getaffinity(0)),
         samples=rows, xms_median_s=xms, shared_with_mo_median_s=total, shared_over_xms=total/xms))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--probe', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--repeat', type=int, default=3)
    args = p.parse_args()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BAGEL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    require(args.repeat > 0, 'no measurements requested')
    paired(args)
