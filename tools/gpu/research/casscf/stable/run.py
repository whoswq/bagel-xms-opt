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

from settings import CASES, DPP16, OPT_IN_CASES, file_record, job, write


def environment(device):
    from tools.gpu.bench.environment import settings
    return settings(len(os.sched_getaffinity(0)), device)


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


def run_dpp16(args, cpus, parser):
    """One explicitly requested, single-card GUGA run, without a BGCSF01 table."""
    profile = OPT_IN_CASES['dpp16']
    if (args.cases != ['dpp16'] or args.tables is not None or args.backend not in (None, 'gpu')
            or args.repeat not in (None, profile.repeats) or args.orbital_extrapolation or args.wide_probe):
        parser.error('Run dpp16 alone: CUDA_BUILD NEW_DIRECTORY --cases dpp16 (one GPU run, no tables)')
    if len(cpus) != profile.threads:
        parser.error(f'Pin {profile.threads} CPU cores for dpp16 with taskset')
    build = args.probe.resolve(strict=True)
    if not (build / 'src/Makefile').is_file():
        parser.error('dpp16 requires a configured CUDA build directory')
    lock = args.lock or Path(os.environ.get('BAGEL_WORK', '.')) / f'.gpu{args.device}.lock'
    env = environment(args.device)
    env.update(GUGA_PERSIST='1', GUGA_TRIAL_FP32='1', GUGA_TRIAL_PASSES='2',
               GUGA_REUSE_TAIL='1', GUGA_SAVE_EVERY='10', GUGA_TRANSFER_PCT='45')
    return subprocess.run(['bash', DPP16 / 'full.sh', build, args.output, lock,
                           ','.join(map(str, cpus)), '48000000000'], env=env).returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('probe', type=Path, help='Probe executable, or CUDA build directory for dpp16')
    ap.add_argument('tables', type=Path, nargs='?', help='CSF table directory, omitted for dpp16')
    ap.add_argument('output', type=Path)
    ap.add_argument('--wide-probe', type=Path,
                    help='GPU executable with per-root CI workspace, required for wide GPU cases')
    ap.add_argument('--cases', choices=(*CASES, *OPT_IN_CASES), nargs='+',
                    help='Defaults to standard cases matching CPU affinity. Long dpp16 runs only when named alone.')
    ap.add_argument('--backend', choices=['cpu', 'gpu', 'both'],
                    help='Default: both where available. GPU-only cases skip the CPU phase.')
    ap.add_argument('--repeat', type=int, help='Number of GPU samples to add per case')
    ap.add_argument('--device', default='0')
    ap.add_argument('--lock', type=Path)
    ap.add_argument('--orbital-extrapolation', action='store_true',
                    help='Enable guarded extrapolation on every backend launched here')
    args = ap.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    names = args.cases or [k for k, p in CASES.items() if not p.gpu_only and len(cpus) == p.threads]
    if not names or len(set(names)) != len(names):
        ap.error('Select unique --cases or use taskset to pin 4 or 8 CPU cores')
    if args.repeat is not None and args.repeat < 1 or not args.device.isdecimal():
        ap.error('Use one device index and positive repetition count')
    if OPT_IN_CASES.keys() & set(names):
        return run_dpp16(args, cpus, ap)
    if args.tables is None:
        ap.error('The standard suite requires PROBE TABLES OUTPUT')
    args.backend = args.backend or 'both'
    cpu_names = [name for name in names if not CASES[name].gpu_only]
    if args.backend == 'cpu' and not cpu_names:
        ap.error(f'Only GPU runs are supported for {", ".join(names)}')
    exe = args.probe.resolve(strict=True)
    gpu_probes = dict.fromkeys(names, exe)
    # Resolve the per-root build and its CSF tables before starting any job.
    # A regular probe may fall back to an expensive host CI on the first macro.
    wide = [name for name in names if CASES[name].wide_ci and args.backend != 'cpu']
    if wide:
        if not args.wide_probe or not args.wide_probe.is_file() or not os.access(args.wide_probe, os.X_OK):
            ap.error(f'GPU runs for {", ".join(wide)} require an executable --wide-probe PATH')
        wide_exe = args.wide_probe.resolve(strict=True)
        for name in wide:
            job(name, True, args.tables, args.orbital_extrapolation)
            gpu_probes[name] = wide_exe
    binaries = {path: file_record(path) for path in {exe, *gpu_probes.values()}}
    lock = args.lock or Path(f'.gpu{args.device}.lock')
    metadata = dict(cpus=cpus, platform=platform.system(), machine=platform.machine())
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
        for name in names if gpu else cpu_names:
            if not gpu and args.backend == 'both' and (args.output / f'{name}-cpu').exists():
                continue
            spec = job(name, gpu, args.tables, args.orbital_extrapolation)
            binary = gpu_probes[name] if gpu else exe
            record = dict(metadata, binary=binaries[binary], table=file_record(Path(spec['bagel'][-1]['csf_table'])))
            count = (args.repeat or CASES[name].repeats) if gpu else 1
            for _ in range(count):
                ok &= launch(binary, spec, args.output, name, gpu, lock, record, env)
    if any(file_record(path) != record for path, record in binaries.items()):
        raise ValueError('Executable changed during the benchmark')
    return int(not ok)


if __name__ == '__main__':
    from tools.gpu.bench.compat import forward
    forward('casscf')
    sys.exit(main())
