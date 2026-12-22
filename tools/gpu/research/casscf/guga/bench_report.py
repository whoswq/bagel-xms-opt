"""Check the single-GPU fixed-input experiment and print paired timings."""
import argparse
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from statistics import median
import sys


def summarize(path, n):
    samples, errors = defaultdict(list), {}
    lines = path.read_text().splitlines()
    if not lines or lines[-1] != 'completed':
        raise ValueError(f'Incomplete file {path}')
    # Keep the original acceptance set for archived runs. New probes
    # explicitly mark the reduced set so a truncated old log cannot pass.
    setup, = [line for line in lines if line.startswith('setup ')]
    legacy = 'protocol=full_gram' not in setup.split()
    split_modes = (0, 13, 18) if legacy else (0,)
    expected = set()
    for j in (0, 1):
        for variant in ('index', 'live', 'full', 'fast', 'fast_full', 'diag'):
            widths = (1,) if variant == 'diag' else (1, 2, 3) if variant.startswith('fast') else (1, 3)
            for roots in widths:
                expected.update((variant, j, roots, s) for s in range(roots))
    for mode in split_modes:
        for name in ('one', 'gram', 'two'):
            expected.update((name, mode, s) for s in range(3))
    if legacy:
        for mods in (13, 18):
            expected.update(('oz', mods, r) for r in (1, 3))
    expected.update(('gram', route) for route in ('dsyrk', 'tiled', 'oz13', 'oz18'))

    rows = 0
    for line in lines[:-1]:
        kind, *fields = line.split()
        d = dict(x.split('=') for x in fields if '=' in x)
        if kind == 'setup':
            rows = int(d['m'])
            if int(d['n']) != n or int(d['dense']) != rows * (n*(n-1)//2)**2:
                raise ValueError('Mismatch in orbital or CSF dimensions')
            continue
        if kind in ('check', 'rdm_check', 'oz_check', 'oz_gram_check'):
            if kind == 'check':
                key = (d['variant'], int(d['pass']), int(d['roots']), int(d['root']))
            elif kind == 'rdm_check':
                key = (d['name'], int(d['route']), int(d['root']))
            elif kind == 'oz_check':
                key = ('oz', int(d['mods']), int(d['m'])/rows)
            else:
                key = ('gram', d['route'])
            err = float(d['rel'])
            if (key in errors or not 0 <= err <= 1.e-12 or int(d.get('failed', 0))
                    or int(d.get('abs_fallback', 0))):
                raise ValueError(f'Invalid or repeated check {line}')
            errors[key] = err
            continue
        if 'sample' not in d:
            continue
        if kind == 'ms':
            entries = [(d['roots'], d['name'], d['value'])]
        elif kind == 'rdm_ms':
            if int(d['route']) not in split_modes or d['choice'] not in ('-1', d['route']):
                raise ValueError(line)
            entries = [('3', 'rdm_' + d['route'] + '_' + d['choice'], d['value'])]
        elif legacy and kind == 'oz_ms':
            entries = [(str(int(d['m'])//rows), 'oz_' + d['mods'] + '_' + k, d[k])
                       for k in ('fp64', 'ozaki')]
        elif kind == 'oz_gram_ms':
            entries = [('1', 'gram_' + k, d[k]) for k in ('tiled', 'dgemm', 'dsyrk', 'oz13', 'oz18')]
        else:
            raise ValueError(line)
        for roots, name, val in entries:
            group = samples[roots, name]
            if int(d['sample']) != len(group) or not (0 < float(val) and isfinite(float(val))):
                raise ValueError(f'Invalid timing {line}')
            group.append(float(val))
    if errors.keys() != expected:
        raise ValueError(f'Missing or unexpected checks {expected ^ errors.keys()}')
    print(f'n={n} checks={len(errors)} max_rel={max(errors.values()):.6g} failed=0 abs_fallback=0',
          file=sys.stderr)
    for roots in ('1', '2', '3'):
        pairs = [('control', 'fast', 9)]
        if roots != '2':
            pairs += [(a, b, 9) for a, b in [('project', 'heads'), ('gather', 'linear'),
                      ('mul', 'live_mul'), ('base', 'index'), ('base', 'live')]]
            if legacy:
                pairs += [(f'oz_{m}_fp64', f'oz_{m}_ozaki', 9) for m in (13, 18)]
        if roots == '1':
            pairs += [('gram_tiled', 'gram_oz' + m, 10) for m in ('13', '18')]
        if roots == '3':
            pairs += [(f'rdm_{m}_-1', f'rdm_{m}_{m}', 8) for m in split_modes]
        for before, after, size in pairs:
            a, b = samples[roots, before], samples[roots, after]
            if len(a) != size or len(b) != size:
                raise ValueError(f'Wrong timing counts for {before}, {after}')
            x, y = median(a), median(b)
            yield n, roots, before, after, size, x, y, round(100 * (1 - y/x), 3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['n', 'roots', 'baseline', 'candidate', 'samples', 'base_ms', 'trial_ms', 'saved_pct'])
    for n, name in [(8, '8'), (10, '10-10'), (12, '12-12')]:
        writer.writerows(summarize(args.directory / f'{name}.txt', n))
