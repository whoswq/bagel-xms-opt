"""Collect completed GPU4PySCF jobs from the time_gpu.py output and run logs."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('times', type=Path)
p.add_argument('logs', type=Path, nargs='+')
p.add_argument('--reference', type=float, default=-996.30033646283118,
               help='TPE CPU PackedWhitenedDF reference in Eh')
args = p.parse_args()


def check(energy, ref, rtol):
    error = abs(energy-ref)
    rel = rtol*max(abs(energy), abs(ref))
    return dict(error_Eh=error, abs_fallback=int(rel < error <= 1e-12),
                failed=int(not error <= max(rel, 1e-12)))


times = [json.loads(s) for s in args.times.read_text().splitlines() if s.strip()]
if len(times) != len(args.logs):
    raise ValueError('supply exactly the ordered logs matching the time_gpu.py records')
results = dict(cpu_reference_Eh=args.reference, runs={})
for log, timing in zip(args.logs, times):
    lines = log.read_text().splitlines()
    if timing['exit_code']:
        raise ValueError(f'{log.name} failed to run')
    entry, = [json.loads(line.split(' ', 1)[1]) for line in lines if line.startswith('GPU4_RESULT ')]
    if (entry['native'] or not entry['converged'] or not entry['residual'] < 1e-12 or
            entry['ao_rank'] != 778 or entry['aux_rank'] != 2874 or entry['diis_space'] != 5):
        raise ValueError(f'{log.name} does not match the benchmark')
    if str(entry['budget']) not in timing['command']:
        raise ValueError(f'{log.name} budget does not match the time record')
    results['runs'][log.name] = dict(timing=timing, GPU4_RESULT=entry,
                                     cpu_rtol_1e_12=check(entry['energy'], args.reference, 1e-12),
                                     cpu_rtol_1e_10=check(entry['energy'], args.reference, 1e-10))
print(json.dumps(results, indent=2))
