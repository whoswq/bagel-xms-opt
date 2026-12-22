"""Keep a private CUDA solver alive for the lifetime of a single CASSecond."""
import os
from pathlib import Path
import re
import socket
import subprocess
import sys


def main(command):
    root = Path.cwd()
    worker_cmd = [root/'worker', '16', 'active.bin', os.getenv('GUGA_TILE_ROWS','131072'),
                  os.getenv('GUGA_SPACE','14'), '100', '--serve', 'oz']
    control, worker_socket = socket.socketpair()
    with control, worker_socket:
        with subprocess.Popen(worker_cmd, stdin=worker_socket, stdout=worker_socket) as worker:
            worker_socket.close()
            try:
                fd = control.fileno()
                env = dict(os.environ,GUGA_WORKER_FD=str(fd))
                subprocess.run(command,check=True,pass_fds=(fd,),env=env)
                steps = [int(m[1]) for p in root.iterdir()
                         if (m:=re.fullmatch(r'macro-(\d+)',p.name)) and p.is_dir()]
                final = max(steps)
                control.sendall(f'-1 {final} 0\n'.encode())
                control.shutdown(socket.SHUT_WR)
                if worker.wait() or (root/f'macro-{final}/solution.bin').stat().st_size!=34763300*5*8:
                    raise RuntimeError('Missing final GUGA checkpoint')
                print(f'resident_complete final={final} checkpoints={len(list(root.glob("macro-*/solution.bin")))}',
                      flush=True)
            finally:
                # Close stdin on any exception so the worker never waits for
                # a macro step after its parent has stopped.
                control.close()


if __name__=='__main__':
    main(sys.argv[1:])
