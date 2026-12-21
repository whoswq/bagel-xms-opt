#!/usr/bin/env python3
"""Launch independent CPU and single-GPU RHF + active_guess + SA-CASSCF runs."""
import argparse
from contextlib import nullcontext
import fcntl
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone

from settings import CASES, file_record, job, write


def environment(device):
    threads = len(os.sched_getaffinity(0))
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(('BAGEL_CAS_', 'BAGEL_CUDA_SIGMA_', 'BAGEL_PROBE_'))
    }
    env.update(
        CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
        OMP_PLACES='cores', OMP_PROC_BIND='close', OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE',
        OMP_STACKSIZE='1G', OMP_MAX_ACTIVE_LEVELS='2', OMP_WAIT_POLICY='PASSIVE', KMP_BLOCKTIME='0',
        I_MPI_FABRICS='shm', I_MPI_PIN='0', OPENBLAS_NUM_THREADS='1',
    )
    return env


def launch(exe, spec, root, name, gpu, lock, metadata, env):
    """Reserve a fresh directory, including for failed runs. Exclude lock waits."""
    with (lock.open('a') if gpu else nullcontext()) as stream:
        if gpu:
            fcntl.flock(stream, fcntl.LOCK_EX)
        index = 1
        while gpu and (root / f'{name}-gpu-{index}').exists():
            index += 1
        folder = root / (f'{name}-gpu-{index}' if gpu else f'{name}-cpu')
        folder.mkdir()
        write(folder / 'input.json', spec)
        write(folder / 'metadata.json', metadata)
        print(datetime.now(timezone.utc).isoformat(), folder, flush=True)
        with (folder / 'run.log').open('wb') as log:
            rc = subprocess.run(
                ['/usr/bin/time', '-f', '%e %U %S %M %x', '-o', 'time.txt', str(exe), 'input.json'],
                cwd=folder, stdout=log, stderr=subprocess.STDOUT, env=env,
            ).returncode
        write(folder / 'exit.json', dict(code=rc, log_bytes=(folder / 'run.log').stat().st_size))
    text = (folder / 'run.log').read_text(errors='replace')
    if rc or 'EXCEPTION' in text or 'CAS_FINAL ' not in text or 'Second-order optimization converged.' not in text:
        print('Failed run', folder, file=sys.stderr)
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('probe', type=Path)
    ap.add_argument('tables', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--cases', choices=CASES, nargs='+')
    ap.add_argument('--backend', choices=['cpu', 'gpu', 'both'], default='both')
    ap.add_argument('--repeat', type=int, help='Number of GPU samples to add per case')
    ap.add_argument('--device', default='0')
    ap.add_argument('--lock', type=Path)
    ap.add_argument('--orbital-extrapolation', action='store_true',
                    help='Enable guarded extrapolation on every backend launched here')
    args = ap.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    names = args.cases or [k for k, p in CASES.items() if len(cpus) == p.threads]
    if not names or len(set(names)) != len(names):
        ap.error('Select unique --cases or use taskset to pin 4 or 8 CPU cores')
    if args.repeat is not None and args.repeat < 1 or not args.device.isdecimal():
        ap.error('Use one device index and positive repetition count')
    exe = args.probe.resolve(strict=True)
    lock = args.lock or Path(f'.gpu{args.device}.lock')
    metadata = dict(binary=file_record(exe), cpus=cpus, platform=platform.system(), machine=platform.machine())
    args.output.mkdir(parents=True, exist_ok=True)
    ok = True
    for gpu in (False, True):
        if args.backend == ('cpu' if gpu else 'gpu'):
            continue
        env = environment(args.device if gpu else '')
        metadata['settings'] = {k: v for k, v in env.items()
                                if k.startswith(('MKL_', 'OMP_', 'CUDA_VISIBLE_DEVICES'))}
        if gpu:
            metadata['gpu'] = subprocess.check_output(
                ['nvidia-smi', '-i', args.device, '--query-gpu=name,uuid,driver_version,memory.total',
                 '--format=csv,noheader'], text=True).strip()
        for name in names:
            if not gpu and args.backend == 'both' and (args.output / f'{name}-cpu').exists():
                continue
            spec = job(name, gpu, args.tables, args.orbital_extrapolation)
            metadata['table'] = file_record(Path(spec['bagel'][-1]['csf_table']))
            count = (args.repeat or CASES[name].repeats) if gpu else 1
            for _ in range(count):
                ok &= launch(exe, spec, args.output, name, gpu, lock, metadata, env)
    if file_record(exe) != metadata['binary']:
        raise ValueError('Executable changed during the benchmark')
    return int(not ok)


if __name__ == '__main__':
    sys.exit(main())
