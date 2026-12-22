"""Check complete fixed-vector coverage and report paired medians."""
from collections import defaultdict
import math
from pathlib import Path
import statistics
import sys

for name in sys.argv[1:]:
    path = Path(name)
    check = {}
    times = defaultdict(dict)
    lines = path.read_text().splitlines()
    if not lines or lines[-1] != 'completed':
        raise ValueError(f'Unfinished: {name}')
    for line in lines:
        label, *fields = line.split()
        if label not in ('check', 'ms'):
            continue
        a = dict(pair.split('=', 1) for pair in fields)
        n = int(a['roots'])
        if label == 'check':
            key = n, a['variant'], int(a['pass']), int(a['root'])
            error = float(a['rel'])
            if not 0 <= error <= 1.e-12 or key in check:
                raise ValueError(line)
            check[key] = error
        else:
            sample = int(a['sample'])
            row = times[n, a['name']]
            value = float(a['value'])
            if not math.isfinite(value) or value <= 0 or sample in row:
                raise ValueError(line)
            row[sample] = value
    configs = [(n, v) for n in (1, 2, 3, 5) for v in ('split', 'fused')]
    if any(v.startswith('group') for _, v in times):
        configs = [(n, v) for n in (1, 2, 3, 5)
                   for v in ('split', 'w6', 'w5', 'group8', 'group6', 'group5')]
    if (set(check) != {(n, v, p, s) for n, v in configs for p in range(2) for s in range(n)}
            or set(times) != set(configs) or any(set(t) != set(range(8)) for t in times.values())):
        raise ValueError(f'Missing coverage: {name}')
    print(path.stem, len(check), 'checks', 'max_relative', max(check.values()))
    for n in (1, 2, 3, 5):
        ms = {v: round(statistics.median(t.values()), 6) for (k, v), t in times.items() if k == n}
        print(path.stem, n, 'ms', ms)
