"""Local provenance. Do not copy the ambient environment wholesale into reports."""
import os
from pathlib import Path
import platform
import resource
import subprocess

from .cases import ROOT


def capture(*cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, errors='replace', cwd=ROOT,
                           timeout=15, env=dict(os.environ, LC_ALL='C'))
        return (p.stdout or p.stderr).strip() if not p.returncode else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def settings(threads, device):
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ('BAGEL_CAS_', 'BAGEL_CUDA_SIGMA_', 'BAGEL_PROBE_', 'GUGA_'))}
    env.pop('BAGEL_NUM_THREADS', None)
    env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               CUDA_VISIBLE_DEVICES=device, OMP_PLACES='cores', OMP_PROC_BIND='close',
               OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE', OMP_STACKSIZE='1G',
               OMP_MAX_ACTIVE_LEVELS='2', OMP_WAIT_POLICY='PASSIVE', KMP_BLOCKTIME='0',
               I_MPI_FABRICS='shm', I_MPI_PIN='0', OPENBLAS_NUM_THREADS='1')
    return env


def provenance(path):
    path = Path(path)
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def executable(path):
    paths = (path, path.parent / '.libs/BAGEL', path.parent / '.libs/libbagel.so')
    return [provenance(p) for p in paths if p.is_file()]


def describe(device, binaries):
    builds = {}
    for exe in set(binaries):
        config = exe.parent.parent / 'config.status'
        makefile = exe.parent / 'Makefile'
        flags = {}
        if makefile.is_file():
            for line in makefile.read_text(errors='replace').splitlines():
                key, sep, val = line.partition(' = ')
                if sep and key in ('CXX', 'CXXFLAGS', 'NVCC', 'NVCCFLAGS', 'CPPFLAGS', 'LDFLAGS', 'LIBS'):
                    flags[key] = val
        builds[str(exe)] = dict(files=executable(exe), flags=flags,
                                config=capture(str(config), '--config') if config.exists() else None)
    gpu = None
    if device:
        gpu = capture('nvidia-smi', '-i', device, '--query-gpu=name,uuid,driver_version,memory.total',
                      '--format=csv,noheader')
    cgroup = Path('/sys/fs/cgroup/memory.max')
    return dict(platform=platform.platform(), cpu=capture('lscpu'), affinity=sorted(os.sched_getaffinity(0)),
                gpu=gpu, memory_max=cgroup.read_text().strip() if cgroup.is_file() else None,
                address_limit=resource.getrlimit(resource.RLIMIT_AS), memlock=resource.getrlimit(resource.RLIMIT_MEMLOCK),
                versions={cmd: capture(cmd, '--version') for cmd in ('nvcc', 'c++', 'mpirun')},
                libraries={k: os.getenv(k) for k in ('MKLROOT', 'I_MPI_ROOT', 'GEMMUL8_ROOT', 'CUDA_HOME')},
                revision=capture('git', 'rev-parse', 'HEAD'), changes=capture('git', 'status', '--short'),
                builds=builds)
