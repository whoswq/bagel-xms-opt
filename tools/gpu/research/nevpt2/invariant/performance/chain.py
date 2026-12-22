"""Single-GPU end-to-end comparison using the same BAGEL front end and SA2 states."""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent


def worker(lib, job, path, method, count):
    import ctypes as ct

    sys.path.insert(0, str(HERE.parent / 'xms/current'))
    import in_memory as cb

    cb.method, cb.device = 'df', 'cuda'
    driver = ct.CDLL(str(lib), mode=ct.RTLD_GLOBAL)
    driver.run_sa2.argtypes = [ct.c_char_p, cb.Consumer, ct.c_int]
    driver.run_sa2.restype = ct.c_int
    if driver.start_runtime():
        raise RuntimeError('BAGEL initialization')
    fn = cb.consume if method == 'dyall' else cb.Consumer()
    os.chdir(path)
    for sample in range(count):
        print('RUN_BEGIN', sample, flush=True)
        t = perf_counter()
        if driver.run_sa2(str(job).encode(), fn, 1):
            raise RuntimeError('SA2 bridge')
        if driver.finish_cuda():
            raise RuntimeError('single device synchronization')
        print(
            'RUN_END',
            json.dumps(dict(elapsed_s=perf_counter() - t, **cb.report), allow_nan=False),
            flush=True,
        )


def read(log, method, sample):
    row = json.loads(re.search('^RUN_END (.*)$', log, re.M)[1])
    stages = list(map(float, re.search('^BRIDGE_TIMES (.*)$', log, re.M)[1].split()))
    _, mol, hf, cas, pt, body, transform, ci, a, b = stages
    ref = log.split('=== SMITH program')[0]
    rhf = re.search(r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)', ref)
    roots = re.findall(r'^\s*\d+ +([01]) +\* +\S+ +(\S+)', ref, re.M)[-2:]
    if not (
        rhf
        and 0 <= float(rhf[2]) < 1.0e-11
        and 'Second-order optimization converged.' in ref
        and [i for i, _ in roots] == ['0', '1']
        and all(0 <= float(r) <= 1.0e-11 for _, r in roots)
        and 0 < pt < body <= row['elapsed_s']
        and abs(body - mol - hf - cas - pt) < 1.0e-8
    ):
        raise ValueError('CASSCF convergence or timing')
    row.update(
        sample=sample,
        molecule_s=mol,
        rhf_s=hf,
        casscf_s=cas,
        post_s=pt,
        transform_s=transform,
        reference_Eh=[a, b],
        rhf_residual=float(rhf[2]),
        fci_residual=[float(r) for _, r in roots],
        cleanup_sync_s=row['elapsed_s'] - body,
    )
    if method == 'xms':
        roots = re.findall(r'^CASPT2_ENERGY_FULLPREC state=(\d+) E=(\S+)', log, re.M)
        states = re.findall(
            r'^CASPT2_STATE state=(\d+) iters=(\d+) residual=(\S+) converged=(\d+) gpu_steps=(\d+)', log, re.M
        )
        stages = re.findall(r'^CASPT2_GPU_(\w+) .*(?:backend=cuda|solved=[1-9])', log, re.M)
        if not (
            stages
            and 'XMS-CASPT2 rotation matrix' in log
            and 'SS-SR internal contraction' in log
            and (sample > 0 or 'AUTO_CODEGEN_V2 active: CASPT2_sourceq' in log)
            and not re.search(r'^CASPT2_GPU_.* failed=[1-9]', log, re.M)
            and [i for i, _ in roots] == [a[0] for a in states] == ['0', '1']
            and all(ok == '1' and 0 <= float(r) < 1.0e-10 for _, _, r, ok, _ in states)
        ):
            raise ValueError('CUDA XMS convergence or dispatch')
        row.update(
            energies_Eh=[float(r) for _, r in roots],
            iterations=[int(r[1]) for r in states],
            cuda_stages=stages,
            gpu_steps=[int(r[4]) for r in states],
            pt_residual=[float(r[2]) for r in states],
        )
    elif not (row['naux'] > 0 and 0 < row['solve_s'] <= pt - transform and row['residual_Eh'] < 1.0e-7):
        raise ValueError('invalid DF solve')
    row['gap_Eh'] = row['energies_Eh'][1] - row['energies_Eh'][0]
    return row


def run(args):
    out = args.out
    out.mkdir()
    result = dict(
        repeat=args.repeat,
        fresh=args.fresh,
        order='balanced',
        eta=1.0e-6,
        s=100.0,
        threads={
            k: os.environ.get(k)
            for k in ('BAGEL_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
        },
        cases={},
    )
    for i, name in enumerate(args.cases):
        case = result['cases'][name] = {}
        for method in ('xms', 'dyall') if i % 2 == 0 else ('dyall', 'xms'):
            cmd = [
                sys.executable,
                '-B',
                __file__,
                '--batch',
                str(args.batch),
                '--package',
                str(args.package),
                '--method',
                method,
                '--cases',
                name,
                '--repeat',
                str(args.repeat),
            ]
            if args.fresh:
                cmd.append('--fresh')
            samples, wall = [], 0.0
            for j in range(args.repeat if args.fresh else 1):
                file = out / (name + '-' + method + '-' + str(j) + '.log')
                start = perf_counter()
                with file.open('xb') as f:
                    subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
                elapsed = perf_counter() - start
                wall += elapsed
                log = file.read_text(errors='replace')
                rows = [read(x, method, k) for k, x in enumerate(log.split('RUN_BEGIN ')[1:])]
                if (
                    len(rows) != (1 if args.fresh else args.repeat + 1)
                    or 'EXCEPTION' in log
                    or 'Convergence not reached' in log
                    or 'using ' + str(os.environ['BAGEL_NUM_THREADS']) + ' threads per process' not in log
                ):
                    raise ValueError('invalid run')
                if args.fresh:
                    rows[0].update(process_s=elapsed, sample=j)
                samples.extend(rows)
            # The cold call is separate. elapsed_s includes C++ teardown and device synchronization.
            measured = samples if args.fresh else samples[1:]
            summary = {k: median(x[k] for x in measured) for k in samples[0] if k.endswith('_s')}
            case[method] = dict(median_s=summary, series_process_wall_s=wall, samples=samples)
            print(name, method, summary, samples[0]['energies_Eh'], flush=True)

        def spread(rows):
            value = max(max(row) - min(row) for row in zip(*rows))
            if value > 1.0e-9:
                raise ValueError('energy changed across runs')
            return value

        case['spread_Eh'] = {
            m: spread([r['energies_Eh'] + [r['gap_Eh']] for r in case[m]['samples']])
            for m in ('xms', 'dyall')
        }
        case['spread_Eh']['reference'] = spread(
            [r['reference_Eh'] for m in ('xms', 'dyall') for r in case[m]['samples']]
        )
        (out / 'chain.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('batch', 'package', 'out'):
        p.add_argument('--' + key, type=lambda x: Path(x).resolve(), required=key != 'out')
    p.add_argument('--repeat', type=int, default=5)
    p.add_argument('--fresh', action='store_true', help='one process per measurement, include launch')
    p.add_argument(
        '--cases',
        nargs='+',
        default=['lih', 'water', 'h2co', 'h2co8'],
        choices=['lih', 'water', 'h2co', 'h2co8'],
    )
    p.add_argument('--method', choices=('xms', 'dyall'))
    args = p.parse_args()
    if args.repeat < 1:
        p.error('--repeat must be positive')
    if args.method:
        name = args.cases[0]
        config = json.loads((args.batch / (name + '.json')).read_text())
        mol = config['bagel'][0]
        for key in ('basis', 'df_basis'):
            mol[key] = str(args.batch / 'basis' / (mol[key] + '.json'))
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder) / 'job.json'
            job.write_text(json.dumps(config))
            worker(
                args.batch / 'batch.so',
                job,
                args.package / name,
                args.method,
                1 if args.fresh else args.repeat + 1,
            )
    else:
        run(args)
