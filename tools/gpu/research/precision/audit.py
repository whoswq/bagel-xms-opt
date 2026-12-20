"""Recheck the archived DF columns without CUDA, or extract them from the original logs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
CASES = {'TPE': 'binary128_sample', 'Oxazole': 'oxazole_diagnostic_1thread'}
METHODS = ('cpu_fp64', 'gpu_fp64', 'ozaki12', 'ozaki14', 'ozaki16', 'ozaki18',
           'ozaki20', 'gpu_compensated')
FIELDS = ['system', 'mu', 'nu', 'ref_norm', 'absolute_product_norm']
FIELDS += [m + suffix for m in METHODS for suffix in ('_error', '_norm')]
FIELDS += ['gpu_fp64_over_limit', 'ozaki18_over_limit']


def require(test, message):
    if not test:
        raise ValueError(message)


def extract(log, system, expected_hash):
    """Retain every printed digit. Store norms common to the eight methods only once."""
    raw = log.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected_hash, f'Unrecognized log: {log}')
    rows = {}
    for line in raw.decode().splitlines():
        if not line.startswith('COLUMN '):
            continue
        _, method, mu, nu, err, ref, norm, mag = line.split()
        row = rows.setdefault((mu, nu), dict(system=system, mu=mu, nu=nu, ref_norm=ref,
                                             absolute_product_norm=mag))
        require((row['ref_norm'], row['absolute_product_norm']) == (ref, mag),
                f'Different references at {mu}, {nu}')
        require(method in METHODS and method+'_error' not in row, f'Unexpected row: {line}')
        row[method+'_error'] = err
        row[method+'_norm'] = norm
    return list(rows.values())


def check(system, sample, rows, extracting):
    # Sampling order in check_whitening.cc. AO indices are zero-based.
    n = sample['n']
    anchors = [(n-1)*j//32 for j in range(1, 33)]
    pairs = [(mu, nu) for nu in anchors for mu in (nu, nu-1, nu//2)]
    require([(int(r['mu']), int(r['nu'])) for r in rows] == pairs, f'{system}: AO pair mismatch')
    require(len(pairs) == sample['columns'] == len(set(pairs)), 'Missing or duplicate columns')

    def numbers(key):
        values = [float(r[key]) for r in rows]
        require(all(math.isfinite(x) and x >= 0 for x in values), f'Invalid {key}')
        return values

    ref = numbers('ref_norm')
    mag = numbers('absolute_product_norm')
    nonzero = [i for i, x in enumerate(ref) if x]
    print(f'{system}  {len(nonzero)}/{len(rows)} nonzero, zero references',
          [p for i, p in enumerate(pairs) if not ref[i]])
    errors = {m: numbers(m+'_error') for m in METHODS}
    failed = {}
    for m, err in errors.items():
        norm = numbers(m+'_norm')
        scale = [max(x, y) for x, y in zip(ref, norm)]
        if m in ('gpu_fp64', 'ozaki18'):
            for row, e, s in zip(rows, err, scale):
                ratio = e / (1e-12 * max(1., s))
                if extracting:
                    row[m+'_over_limit'] = ratio
                recorded = float(row[m+'_over_limit'])
                require(math.isclose(recorded, ratio, rel_tol=1e-14), 'Plot value mismatch')
        failed[m] = {i for i, e in enumerate(err) if e > 1e-12*max(1., scale[i])}
        fallback = sum(1e-12*s < e <= 1e-12 for e, s in zip(err, scale))
        matrix_error = math.hypot(*err)
        matrix_scale = max(math.hypot(*ref), math.hypot(*norm))
        counts = dict(nonzero=len(nonzero), failed=len(failed[m]), abs_fallback=fallback,
                      matrix_failed=int(matrix_error > 1e-12*max(1., matrix_scale)),
                      matrix_abs_fallback=int(1e-12*matrix_scale < matrix_error <= 1e-12),
                      worst_pair=list(pairs[err.index(max(err))]) if max(err) else None)
        saved = sample['methods'][m]
        for k, v in counts.items():
            require(saved[k] == v, f'{system} {m}: {k} mismatch')
        for k, v in [('matrix_error', matrix_error), ('matrix_scale', matrix_scale),
                     ('max_column', max(err))]:
            require(math.isclose(saved[k], v, rel_tol=1e-12), f'{system} {m}: {k} mismatch')
        groups = [sum(i % 3 == k for i in failed[m]) for k in range(3)]
        print(f'{m:16s} failed={len(failed[m]):2d} {groups}  abs_fallback={fallback:2d}'
              f'  max={max(err):.6e}  Frobenius={matrix_error:.6e}')

    cpu, gpu = failed['cpu_fp64'], failed['gpu_fp64']
    print('Common failures', len(cpu & gpu), 'CPU only', [pairs[i] for i in sorted(cpu-gpu)],
          'GPU only', [pairs[i] for i in sorted(gpu-cpu)])
    oz = errors['ozaki18']
    for m in ('cpu_fp64', 'gpu_fp64'):
        e = errors[m]
        ratios = [e[i]/oz[i] for i in nonzero if oz[i]]
        require(len(ratios) == len(nonzero), 'Undefined ratio for nonzero column')
        print(m, 'vs Ozaki II 18, smaller Ozaki error', sum(r > 1 for r in ratios),
              'paired min/median/max', min(ratios), median(ratios), max(ratios),
              'max/max', max(e)/max(oz), 'Frobenius ratio', math.hypot(*e)/math.hypot(*oz))
        i = e.index(max(e))
        print('Worst pair', pairs[i], 'absolute product / reference', mag[i]/ref[i])


def check_energies(data):
    comp = data['compensated_cpu']
    base = data['historical_conventional_cpu']
    runs = data['gpu_runs']
    require(len(runs) == 3, 'Incomplete GPU series')
    for r in [base, comp, *runs]:
        require(math.isfinite(r['energy']) and 0 <= r['residual'] < data['threshold'],
                'Invalid convergence record')
    for i, r in enumerate(runs, 1):
        for cpu, key in [(base, 'vs_conventional_cpu'), (comp, 'vs_compensated_cpu')]:
            delta = r['energy'] - cpu['energy']
            fail = int(abs(delta) > data['energy_atol'])
            require(r[key] == dict(error=abs(delta), failed=fail, abs_fallback=0),
                    f'GPU run {i}: {key} mismatch')
            print(f'GPU run {i} {key} signed={delta:+.9e} Eh failed={fail}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, nargs=2, metavar=('TPE_LOG', 'OXAZOLE_LOG'),
                        help='rebuild the table from the two original check_whitening logs')
    parser.add_argument('--table', type=Path, default=HERE/'columns.csv')
    args = parser.parse_args()
    data = json.loads((HERE.parent/'rhf_whitening.json').read_text())
    if args.logs:
        rows = []
        for (system, key), log in zip(CASES.items(), args.logs):
            rows.extend(extract(log, system, data[key]['log_sha256']))
    else:
        with args.table.open(newline='') as f:
            reader = csv.DictReader(f)
            require(reader.fieldnames == FIELDS, 'CSV header mismatch')
            rows = list(reader)
    require({r['system'] for r in rows} == set(CASES), 'Unexpected systems')
    for system, key in CASES.items():
        check(system, data[key], [r for r in rows if r['system'] == system], bool(args.logs))
    check_energies(data)
    if args.logs:
        with args.table.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
