"""Run one GPU job in a bounded cgroup v2, and report RSS and scope high water."""
from pathlib import Path
import os
import resource
import subprocess
import sys
import time
import pool

if len(sys.argv)<3:
    raise SystemExit("usage: limit.py JOB_BYTES PROGRAM [ARG...]")
budget = int(sys.argv[1])
if budget < 1:
    raise SystemExit('Expected a positive byte limit')
if sys.argv[2] != '--inside':
    budget = pool.reserve(min(budget, int(os.environ.get('GUGA_HOST_BYTES',budget))))
    if budget < os.sysconf('SC_PAGE_SIZE'):
        raise SystemExit('Invalid effective host limit')
    # MemoryMax also covers the CUDA runtime, pinned data and child processes.
    # Refuse to run if the session lacks an enforceable memory controller.
    os.execvp('systemd-run', ['systemd-run','--user','--scope','--quiet',
              '-p', f'MemoryMax={budget}', '-p', 'MemorySwapMax=0',
              sys.executable,'-B',str(Path(__file__).resolve()),str(budget),
              '--inside',*sys.argv[2:]])

group = next(x[3:] for x in Path('/proc/self/cgroup').read_text().splitlines()
             if x.startswith('0::/'))
scope = Path('/sys/fs/cgroup')/group.lstrip('/')
def counter(name):
    return int((scope/name).read_text().strip())

cap = counter('memory.max')
if not 0 < cap <= budget or counter('memory.swap.max') != 0:
    raise SystemExit('No enforceable memory limit')
pool.activate(scope, cap)
print(f'limit_bytes={cap} initial_bytes={counter("memory.current")}',flush=True)
start = time.monotonic()
rc = subprocess.run(sys.argv[3:], env=dict(os.environ,GUGA_HOST_BYTES=str(cap))).returncode
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
print(f'exit_code={rc} scope_peak_bytes={counter("memory.peak")} rss_bytes={rss} '
      f'wall_s={time.monotonic()-start:.6f}',flush=True)
raise SystemExit(rc if rc>=0 else 128-rc)
