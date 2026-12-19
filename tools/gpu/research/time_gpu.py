"""Record fresh-process wall time and sample device memory on an exclusive GPU."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import threading
import time


def run(command, log, device='0'):
    """Sample all memory on the physical device. CUDA visibility is set by the caller."""
    with log.open('x') as output, subprocess.Popen(
            ['nvidia-smi', '-i', device, '--query-gpu=memory.used',
             '--format=csv,noheader,nounits', '--loop-ms=100'],
            stdout=subprocess.PIPE, text=True) as monitor:
        try:
            baseline = int(monitor.stdout.readline())
            samples = []
            reader = threading.Thread(target=lambda: samples.extend(
                int(line) for line in monitor.stdout if line.strip().isdigit()))
            reader.start()
            utc = datetime.now(timezone.utc).isoformat()
            start = time.perf_counter()
            result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
            elapsed = time.perf_counter() - start
        finally:
            monitor.terminate()
            monitor.wait()
        reader.join()
    if not samples:
        raise RuntimeError('no device memory samples recorded')
    return dict(command=command, start_utc=utc, exit_code=result.returncode, wall_seconds=elapsed,
                device=device, samples=len(samples), idle_MiB=baseline, peak_MiB=max(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='0', help='physical GPU index for nvidia-smi')
    parser.add_argument('log', type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error('missing command')
    record = run(args.command, args.log, args.device)
    print(json.dumps(record), flush=True)
    return record['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
