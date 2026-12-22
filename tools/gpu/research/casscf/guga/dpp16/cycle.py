"""Single-rank GPU worker called once per actual CASSecond macro iteration."""
from pathlib import Path
import math
import os
import re
import subprocess
import sys
import socket
import time

root = Path.cwd()
here = Path(__file__).resolve().parent
it, parent = map(int,sys.argv[1:3])
tol = float(sys.argv[3])
if not (0 < tol <= 1.e-10 and -1 <= parent < it):
    raise ValueError('Invalid iteration or CI tolerance')
name = f'macro-{it}'
folder = root/name
folder.mkdir()
start = time.monotonic()


def run(cmd, filename, **kwargs):
    with (folder/filename).open('x') as out:
        subprocess.run(cmd,cwd=folder,stdout=out,stderr=subprocess.STDOUT,check=True,**kwargs)


def clear_cache(path):
    # A checkpoint is still restartable after dropping its clean cache pages.
    with path.open('rb') as inp:
        os.fsync(inp.fileno())
        os.posix_fadvise(inp.fileno(),0,0,os.POSIX_FADV_DONTNEED)


(folder/'active.bin').symlink_to('../'+name+'.bin')
(folder/'cpu.json').symlink_to('../cpu.json')  # input geometry only
resident = 'GUGA_WORKER_FD' in os.environ
if parent<0:
    run([root/'model','16','active.bin'],'model.log')
    run([sys.executable,'-B',here/'guess.py'],'guess.log')
    guess='guess.bin'
else:
    guess='roots.bin'
    if not resident or (root/f'macro-{parent}/solution.bin').is_file():
        (folder/guess).symlink_to(f'../macro-{parent}/solution.bin')
if resident:
    with socket.socket(fileno=int(os.environ['GUGA_WORKER_FD'])) as control:
        control.sendall(f'{it} {parent} {tol:.17g}\n'.encode())
        with control.makefile('rb') as inp:
            if inp.readline(64)!=f'ok {it}\n'.encode():
                raise RuntimeError('CUDA worker stopped before completing the current step')
else:
    env=dict(os.environ,GUGA_CI_TOL=str(tol))
    cmd=[root/'worker','16','active.bin',os.environ.get('GUGA_TILE_ROWS','131072'),
         os.environ.get('GUGA_SPACE','14'),'100',guess,'oz']
    run(cmd,'ci.log',env=env)
log=(folder/'ci.log').read_text()
matches=re.findall(r'^converged iterations=(\d+) restarts=(\d+) actions=(\d+) max_rms=(\S+)',log,re.M)
if len(matches)!=1 or 'fp64_audit=1' not in log or 'probe failed' in log:
    raise ValueError('Missing GPU residual audit')
iters,restarts,actions,residual=matches[0]
energies=[float(x) for x in re.findall(r'^root=\d+ total=(\S+)',log,re.M)]
if not (0<=float(residual)<tol and len(energies)==5 and all(map(math.isfinite,energies))
        and sorted(energies)==energies):
    raise ValueError('Rejected CI output')
run([sys.executable,'-B',here/'orbital.py','.'],'rdm.log')
if 'checks=30 failed=0' not in (folder/'rdm.log').read_text():
    raise ValueError('Density checks missing')
if parent>=0 and not resident:
    run([root/'overlap','34763300',guess,'solution.bin'],'transport.log')
    clear_cache(folder/guess)
if (folder/'solution.bin').exists():
    clear_cache(folder/'solution.bin')
elif not resident:
    raise ValueError("Missing checkpoint")
if resident and parent>=0 and 'mean_retained=' not in (folder/'transport.log').read_text():
    raise ValueError("Missing root transport audit")
(folder/'energies.txt').write_text(residual+'\n'+'\n'.join(map(str,energies))+'\n')
print(f'GUGA_WORK iter={it} iterations={iters} restarts={restarts} actions={actions} '
      f'rms={residual} worker_s={time.monotonic()-start:.6f}',flush=True)
