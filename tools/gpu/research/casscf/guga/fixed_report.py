"""Validate the coverage of the final fixed-operator run and tabulate paired medians."""
import argparse
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from statistics import median
import sys


def summarize(path, n):
    samples = defaultdict(list)
    checks = defaultdict(list)
    lines = path.read_text().splitlines()
    if not lines or lines[-1] != 'passed failed=0 abs_fallback=0':
        raise ValueError(f'{path} is incomplete')
    for line in lines:
        key, *args = line.split()
        if key == 'size':
            if list(map(int, args[:2])) != [n, n]:
                raise ValueError('Wrong active space')
        elif key.endswith('_ms'):
            cols = {'action_ms': 2, 'assemble_ms': 1, 'repack_ms': 1}.get(key, 0)
            group = (key, *args[:cols])
            a, b = map(float, args[-2:])
            if int(args[cols]) != len(samples[group]) or not all(isfinite(v) and v > 0 for v in [a, b]):
                raise ValueError('Invalid timing sample')
            samples[group].append((a, b))
        elif key in ('operators', 'ordered', 'diagonal', 'sigma', 'hamiltonian', 'lane_error', 'repack_error'):
            if key in ('operators', 'ordered') and int(args[0]) != n*n:
                raise ValueError('Incomplete generator comparison')
            checks[key].append(float(args[-1]))
            if key == 'hamiltonian':
                checks['matrix_norm'].append(float(args[-2]))
    expected = {('setup_ms',): 5}
    for count in ('1', '3'):
        expected['repack_ms', count] = 9
        for mode in ('0', '1', '2'):
            expected['action_ms', count, mode] = 9
    counts = dict(operators=1, ordered=1, diagonal=2, sigma=12, repack_error=2)
    if n < 12:
        counts.update(hamiltonian=2, matrix_norm=2, lane_error=4)
        expected['explicit_setup_ms',] = 5
        for width in ('1', '2', '4', '8'):
            expected['assemble_ms', width] = 9
    if {k: len(v) for k, v in checks.items()} != counts or {k: len(v) for k, v in samples.items()} != expected:
        raise ValueError('Incomplete checks or timings')
    if not all(0 <= error <= 1.e-12 for group in checks.values() for error in group):
        raise ValueError('Nonfinite or out-of-tolerance fixed operator')
    for group, values in samples.items():
        a, b = map(median, zip(*values))
        yield n, ' '.join(group), len(values), a, b, round(100*(1-b/a), 3)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path)
    args = ap.parse_args()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['n', 'operation', 'samples', 'baseline_ms', 'candidate_ms', 'time_saved_percent'])
    for n, name in [(8, '8'), (10, '10-10'), (12, '12-12')]:
        writer.writerows(summarize(args.directory / f'{name}.txt', n))
