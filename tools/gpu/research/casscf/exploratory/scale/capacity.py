"""Check the actual device/host placement of Stilbene SA3-CAS(14,14).

Stop the diagnostic after one completed orbital macro if CI fell back to
the host. That job cannot test device CI. Never treat a prefix as converged.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic

from csf_counts import verify_table

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diagnostics import environment, fields, require, write



def available():
    return int(re.search(r'MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text())[1])


def execute(args):
    src = HERE / 'inputs/stilbene14.json'
    table = args.table.resolve(strict=True)
    require(verify_table(table)['norb'] == 14, 'Expected CAS(14,14)')
    exe = args.exe.resolve(strict=True)
    inp = json.loads(src.read_text())
    for b in inp['bagel']:
        if 'csf_table' in b:
            b['csf_table'] = str(table)
    out = args.output
    out.mkdir(parents=True)
    write(out / 'input.json', inp)
    cfg = dict(
        template=src.name, table=table.name, program=exe.name,
        cpus=sorted(os.sched_getaffinity(0)),
    )
    require(len(cfg['cpus']) == 8, 'Pin to eight physical cores')
    write(out / 'config.json', cfg)
    with args.lock.open('a') as lock, (out / 'run.log').open('wb') as log, (out / 'gpu.csv').open(
        'x'
    ) as smi:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require(available() > 64 * 1024**2, 'Insufficient free host memory for the diagnostic')
        t = monotonic()
        reason = 'process ended'
        peak = 0
        first_seen = {}
        sampler = subprocess.Popen(
            [
                'nvidia-smi',
                '-i',
                '0',
                '--query-gpu=timestamp,memory.used,utilization.gpu',
                '--format=csv,noheader,nounits',
                '-lms',
                '500',
            ],
            stdout=smi,
        )
        try:
            with subprocess.Popen(
                [str(exe), 'input.json'], cwd=out, env=environment('0'), stdout=log, stderr=subprocess.STDOUT
            ) as proc:
                try:
                    while proc.poll() is None:
                        try:
                            proc.wait(timeout=0.5)
                            break
                        except subprocess.TimeoutExpired:
                            pass
                        status = Path(f'/proc/{proc.pid}/status')
                        try:
                            usage = re.search(r'VmHWM:\s+(\d+)', status.read_text())
                        except (FileNotFoundError, ProcessLookupError):
                            break
                        if usage:
                            peak = max(peak, int(usage[1]))
                        text = (out / 'run.log').read_text(errors='replace')
                        for key in (
                            'RHF_RESULT',
                            'using host CI',
                            'NATIVE_CSF_FCI_DONE',
                            'STEP_RESULT 0',
                            'MACRO_WALL 0',
                        ):
                            if key in text:
                                first_seen.setdefault(key, round(monotonic() - t, 3))
                        if peak > 80 * 1024**2 or available() < 16 * 1024**2:
                            reason = 'host memory guard'
                            break
                        if 'using host CI' in text and 'MACRO_WALL 0' in text and 'CAS_FINAL' not in text:
                            reason = 'host CI fallback confirmed through the first macro'
                            break
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                    proc.wait()
        finally:
            sampler.terminate()
            sampler.wait()
    text = (out / 'run.log').read_text(errors='replace')
    results = dict(
        config=cfg,
        stop=reason,
        elapsed_s=monotonic() - t,
        exit_code=proc.returncode,
        observed_peak_rss_KiB=peak,
        observed_peak_gpu_MiB=max(int(s.split(',')[1]) for s in (out / 'gpu.csv').read_text().splitlines()),
        seconds_to_marker=first_seen,
        rhf=fields(text, 'RHF_RESULT'),
        fallback='using host CI' in text,
        exception=re.findall(r'EXCEPTION RAISED:\s*(.*)', text),
        first_ci=re.findall(r'^NATIVE_CSF_FCI_DONE (.*)$', text, re.M)[:1],
        first_residual=re.findall(r'^STEP_RMS 0 (.*)$', text, re.M)[:1],
        first_macro_s=re.findall(r'^MACRO_WALL 0 (.*)$', text, re.M)[:1],
        converged='Second-order optimization converged.' in text and 'CAS_FINAL' in text,
    )
    if (out / 'casscf.log').is_file():
        fci = re.search(r'FCI and RDMs\s+(\S+)', (out / 'casscf.log').read_text())
        if fci:
            results['fci_rdm_s'] = float(fci[1])
    write(out / 'capacity.json', results)
    print(json.dumps(results, indent=2))
    return int(results['fallback'] or not results['converged'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('exe', type=Path)
    ap.add_argument('table', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--lock', type=Path, required=True)
    raise SystemExit(execute(ap.parse_args()))
