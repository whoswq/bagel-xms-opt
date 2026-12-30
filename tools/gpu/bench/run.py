"""Allocate fresh, independently timed processes. Device lock waiting is outside the wall clock."""
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

from .cases import CASES, HF_METHODS, LOCAL, select
from .environment import describe, settings, executable, provenance
from .prepare import PRECISION_SCHEMA, prepare, write


def destination(args):
    if args.output:
        return args.output.resolve()
    tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    return LOCAL / ('runs' if args.command == 'run' else 'prepared') / tag


def driver_for(args, name):
    case = CASES[name]
    if args.wide_probe and case.get('legacy', {}).get('wide_ci'):
        if args.method != 'casscf':
            raise ValueError('The legacy wide probe only supports CASSCF energy')
        return 'wide'
    return case['driver']


def binary(args, name, mode):
    driver = driver_for(args, name)
    if driver == 'wide':
        exe = args.wide_probe
    elif mode == 'gpu' and getattr(args, 'cuda_build', None):
        exe = args.cuda_build / 'src/BAGEL'
    else:
        exe = args.cpu_binary if mode == 'cpu' else args.gpu_binary
    if not exe:
        raise ValueError(f'Provide --{mode}-binary or BAGEL_{mode.upper()}_BINARY')
    exe = Path(exe).resolve(strict=True)
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise ValueError(f'Not an executable file: {exe}')
    return exe


@contextmanager
def gpu_samples(folder, device):
    """Sample asynchronously. Keep counters separate from allocator estimates."""
    if not device or not shutil.which('nvidia-smi'):
        yield None
        return
    trace = folder/'gpu-memory.csv'
    with trace.open('xb') as stream:
        try:
            sampler = subprocess.Popen(['nvidia-smi', '-i', device, '--query-compute-apps=pid,used_memory',
                                        '--format=csv,noheader,nounits', '-lms', '250'],
                                       stdout=stream, stderr=subprocess.DEVNULL)
        except OSError:
            yield None
            return
        try:
            yield trace
        finally:
            sampler.terminate()
            try:
                sampler.wait(timeout=2)
            except subprocess.TimeoutExpired:
                sampler.kill()
                sampler.wait()


@contextmanager
def device_lock(path):
    """Leave lock contention outside the timed process. CPU jobs pass None."""
    with (path.open('a') if path else nullcontext()) as stream:
        if stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def launch(cmd, folder, env, *, monitor=nullcontext):
    """Run an optional per-process monitor inside the same timing and sampling path."""
    device = env['CUDA_VISIBLE_DEVICES']
    with gpu_samples(folder, device if cmd[0] != 'bash' else '') as trace:
        result, pid = measure(cmd, folder, env, monitor=monitor)
    if trace:
        samples = []
        for line in trace.read_text(errors='replace').splitlines():
            owner, _, mib = line.partition(',')
            if owner.strip() == str(pid) and mib.strip().isdigit():
                samples.append(int(mib))
        result.update(gpu_process_samples=len(samples), gpu_process_peak_mib=max(samples, default=None))
    return result


def measure(cmd, folder, env, *, monitor=nullcontext):
    with (folder/'run.log').open('xb') as log:
        start = time.perf_counter()
        with subprocess.Popen(cmd, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
            with monitor(proc.pid):
                _, status, usage = os.wait4(proc.pid, 0)
                wall = time.perf_counter() - start
                proc.returncode = os.waitstatus_to_exitcode(status)
    return dict(code=proc.returncode, wall_s=wall, peak_rss_kib=usage.ru_maxrss,
                log_bytes=(folder/'run.log').stat().st_size), proc.pid


def run(args, root):
    if args.repeat < 1 or not args.device.isdecimal() or not 0 < args.threads <= len(os.sched_getaffinity(0)):
        raise ValueError('Use a positive repeat count, one GPU index and threads within CPU affinity')
    args.tables = args.tables or LOCAL / 'tables'
    keys = select(args.cases, args.method, args.tasks, args.backend)
    binaries = {key: binary(args, *key) for key in keys}
    specs = prepare(args, root/'inputs')
    device = args.device if any(mode == 'gpu' for _, mode in specs) else None
    env_dir = root/'environment'
    env_dir.mkdir()
    builds = list(binaries.values())
    system = describe(device, builds)
    write(env_dir/'system.json', system)
    lock = args.lock or Path(os.environ.get('BAGEL_WORK', LOCAL)) / f'.gpu{args.device}.lock'
    if not args.lock and not os.environ.get('BAGEL_WORK'):
        LOCAL.mkdir(parents=True, exist_ok=True)
    jobs = [dict(case=case, backend=mode, sample=i, driver=driver_for(args, case))
            for i in range(1, args.repeat+1) for case, mode in specs]
    write(root/'plan.json', dict(method=args.method, tasks=args.tasks, precision_schema=PRECISION_SCHEMA,
                                 precision=args.precision, device=device,
                                 reuse_df=not args.no_reuse_df, threads=args.threads, jobs=jobs))
    for row in jobs:
        name, mode = row['case'], row['backend']
        gpu = mode == 'gpu'
        folder = root / mode / f"{name}-{row['sample']}"
        folder.mkdir(parents=True)
        spec = specs[name, mode]
        write(folder/'input.json', spec)
        exe = binaries[name, mode]
        env = settings(args.threads, args.device if gpu else '')
        cmd = [str(exe), 'input.json']
        meta = dict(command=cmd, files=executable(exe), settings={k: v for k,v in env.items()
                    if k.startswith(('OMP_', 'MKL_', 'KMP_', 'CUDA_VISIBLE_DEVICES',
                                     'I_MPI_', 'OPENBLAS_'))})
        if args.method not in HF_METHODS:
            block = spec['bagel'][3]
            if block['title'] == 'forces':
                block = block['method'][0]
            if not CASES[name].get('auto_table') or Path(block['csf_table']).is_absolute():
                meta['table'] = provenance(block['csf_table'])
        write(folder/'metadata.json', meta)
        print(folder, flush=True)
        try:
            with device_lock(lock if gpu else None):
                if meta['files'] != system['builds'][str(exe)]['files']:
                    raise ValueError('Executable changed before launch')
                result = launch(cmd, folder, env)
                result['unchanged'] = executable(exe) == meta['files']
                if 'table' in meta:
                    result['unchanged'] &= provenance(meta['table']['path']) == meta['table']
        except (ValueError, OSError) as exc:
            result = dict(code=None, error=str(exc))
        write(folder/'exit.json', result)
