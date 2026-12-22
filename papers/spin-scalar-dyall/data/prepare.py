"""Build paper tables from the archived, unrounded reports without a chemistry runtime."""
import argparse
import csv
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
BASE = PAPER.parents[1] / 'tools/gpu/research/nevpt2/invariant'
METHODS = {'balanced': 'Second', 'cubic': 'Third', 'xms': 'XMS'}


def read(path):
    with (BASE / path).open(newline='') as f:
        return list(csv.DictReader(f))


def index(path, *keys):
    rows = read(path)
    data = {tuple(r[k] for k in keys): r for r in rows}
    if len(rows) != len(data):
        raise ValueError(f'Duplicate entries in {path}')
    return data


def state(r):
    return (float(r['S0_MAE_mEh']) + float(r['S1_MAE_mEh'])) / 2


def gap_changes(metrics):
    """Compare paired gaps directly, before averaging or taking errors against FCI."""
    points = read('cubic/results/points.csv')

    def gap(r, method):
        return 1000 * (float(r[method + '_S1_Eh']) - float(r[method + '_S0_Eh']))

    for panel, sample, tag in [
        ('original', 'matched', 'Original'),
        ('transfer', 'transfer_matched', 'Additional'),
    ]:
        rows = [r for r in points if r['panel'] == panel and r['status'] == 'matched']
        for method in (*METHODS, 'full_cubic'):
            ref = metrics[sample, method]
            mae = mean(abs(gap(r, method) - gap(r, 'fci')) for r in rows)
            if len(rows) != int(ref['count']) or abs(mae - float(ref['gap_MAE_mEh'])) > 1e-9:
                raise ValueError(f'Inconsistent gap statistics in {sample} for {method}')
        for method, label, digits in [('balanced', 'Order', 3), ('full_cubic', 'Projection', 4)]:
            delta = mean(abs(gap(r, method) - gap(r, 'cubic')) for r in rows)
            yield rf'\newcommand{{\{tag}{label}}}{{{delta:.{digits}f}}}'


def row(*cells):
    return ' & '.join(map(str, cells)) + r' \\'


def numbers(r, keys, digits=3):
    return [f'{float(r[key]):.{digits}f}' for key in keys.split()]


def scans(metrics):
    for sample, label, n in [
        ('original', 'Original', 35),
        ('matched', r'\enspace Matched', 34),
        ('transfer', 'Additional', 12),
        ('transfer_matched', r'\enspace Matched', 11),
    ]:
        rows = [metrics[sample, name] for name in METHODS]
        if any(int(r['count']) != n for r in rows):
            raise ValueError(sample)
        cells = [f'{state(r):.3f}' for r in rows]
        for key in ('gap_MAE_mEh', 'gap_RMSE_mEh'):
            cells.extend(f'{float(r[key]):.3f}' for r in rows)
        yield row(label, n, *cells)


def torsion():
    data = index('torsion/metrics.csv', 'model', 'sample', 'method')
    for cas, sample, label in [
        ('22', 'all', 'CAS(2,2)'),
        ('22', 'matched', r'\enspace Matched'),
        ('43', 'all', 'CAS(4,3)'),
    ]:
        if cas == '43':
            yield r'\addlinespace'
        for name, method in METHODS.items():
            r = data[cas, sample, name]
            twist = r['twist90_error_mEh']
            yield row(
                label,
                method,
                r['n'],
                *numbers(r, 'S0_MAE_mEh S1_MAE_mEh gap_MAE_mEh'),
                f'${float(twist):+.3f}$' if twist else '---',
            )
            label = ''


def crossings():
    data = index('torsion/ci/summary.csv', 'cas', 'method')
    for cas in ('22', '43'):
        if cas == '43':
            yield r'\addlinespace'
        label = f'CAS({cas[0]},{cas[1]})'
        for name, method in METHODS.items():
            r = data[cas, name]
            if float(r['residual_gap_Eh']) >= 4e-10 or float(r['min_slope_Eh_rad']) <= 0:
                raise ValueError((cas, name))
            delta = float(r['delta_deg'])
            yield row(
                label,
                method,
                *numbers(r, 'gap_at_fci_mEh'),
                f'${delta:+.3f}$',
                *numbers(r, 'fci_gap_at_prediction_mEh'),
                *numbers(r, 'slope_theta_Eh_rad slope_tau_Eh_rad', 5),
            )
            label = ''


def double_zeta():
    roots = index('torsion/ccpvdz/summary.csv', 'cas', 'method')
    controls = index('torsion/ccpvdz/mrci/comparison.csv', 'control')
    for name, method in METHODS.items():
        key = 'second' if name == 'balanced' else name
        r = roots['43', key]
        gaps = [
            float(controls[c,][key + '_gap_eV'])
            for c in ('common', 'relaxed', 'common_Q', 'relaxed_Q')
        ]
        yield row(
            method,
            *numbers(r, 'theta_deg slope_theta_Eh_rad slope_tau_Eh_rad', 5),
            *(f'{g:.5f}' for g in gaps),
        )


def timings():
    labels = {
        'sto-3g': 'STO-3G',
        '6-31g': '6-31G',
        'cc-pvdz': 'cc-pVDZ',
        'aug-cc-pvdz': 'aug-cc-pVDZ',
        'cc-pvtz': 'cc-pVTZ',
        'ci-xms': 'XMS crossing',
        'ci-second': 'Second-order crossing',
        'ci-cubic': 'Third-order crossing',
    }
    rows = read('performance/scaling/times.csv')
    if len(rows) != 12:
        raise ValueError('Expected 12 timing cases')
    for r in rows:
        case = r['case']
        if case in ('cas2', 'ci-xms'):
            yield r'\addlinespace'
        label = 'cc-pVDZ' if case.startswith('cas') else labels[case]
        yield row(
            label,
            '(' + r['cas'].replace('in', ',') + ')',
            r['n'],
            *numbers(r, 'xms_ms original_ms dyall_ms dyall_over_xms', 2),
        )


def audit():
    """Reproduce the tables from individual records. Keep numerical failures visible."""
    subprocess.run([sys.executable, '-B', 'cubic/validate_results.py'], cwd=BASE, check=True)
    dz = 'torsion/ccpvdz'
    mr = dz + '/mrci'
    tasks = [
        ('torsion/ci_report.py', [], 'torsion/ci', 'grid.csv summary.csv checks.json'),
        ('torsion/dz_report.py', [dz], dz, 'summary.csv cut.csv comparison.json'),
        (
            'torsion/dz_mr_report.py',
            [mr + '/energies.json'],
            mr,
            'comparison.csv signed.csv checks.json',
        ),
        ('performance/scaling/report.py', [], 'performance/scaling', 'times.csv checks.json'),
        ('torsion/validate.py', [], 'torsion', 'metrics.csv points.csv checks.json'),
    ]
    with TemporaryDirectory() as folder:
        for script, args, source, files in tasks:
            out = Path(folder).resolve() / Path(script).stem
            run = subprocess.run(
                [sys.executable, '-B', script, *args, out], cwd=BASE, capture_output=True, text=True
            )
            if run.returncode:
                if (
                    script != 'torsion/validate.py'
                    or run.returncode != 1
                    or run.stderr.strip() != 'XMS cross-run discrepancies recorded in checks.json'
                ):
                    raise SystemExit(run.stderr or run.stdout)
                failures = json.loads((out / 'checks.json').read_text())[
                    'integrated_xms_failed_cases'
                ]
                if failures != [['22', 90]]:
                    raise SystemExit(f'Unexpected XMS discrepancies {failures}')
                print(
                    'WARNING: archived XMS cross-run check failed at CAS(2,2), 90 deg.',
                    file=sys.stderr,
                )
            for name in files.split():
                if (BASE / source / name).read_bytes() != (out / name).read_bytes():
                    raise SystemExit(f'Report differs from the archive in {source}/{name}')
            print(f'Reproduced {source}/{files}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument(
        '--audit', action='store_true', help='verify tables and replay archived reports'
    )
    args = parser.parse_args()
    if args.audit:
        audit()
    metrics = index('cubic/results/metrics.csv', 'sample', 'method')
    lines = ['% Generated by data/prepare.py from invariant reports.']
    lines.extend(gap_changes(metrics))
    for key, rows in [
        ('Scan', scans(metrics)),
        ('Twist', torsion()),
        ('Crossing', crossings()),
        ('DoubleZeta', double_zeta()),
        ('Timing', timings()),
    ]:
        lines.extend(['\\newcommand{\\' + key + 'Rows}{%', *rows, '}'])
    path = PAPER / 'tables.tex'
    content = '\n'.join(lines) + '\n'
    if args.check or args.audit:
        if path.read_text() != content:
            raise SystemExit(f'Stale paper data in {path.name}')
    else:
        path.write_text(content)


if __name__ == '__main__':
    main()
