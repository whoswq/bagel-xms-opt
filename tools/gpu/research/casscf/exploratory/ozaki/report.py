"""Check completeness and summarize fixed full-output operator comparisons."""

from collections import Counter
from pathlib import Path
from statistics import median
import argparse
import json
import math

MODES = (0, 12, 13, 14, 15, 16, 18, 20)
HVP_LABELS = ["split", *map(str, MODES)] + [
    f"{family}{mod}" for family in ("reduce", "project", "half") for mod in (12, 13, 14, 15, 16)]
STAGES = {
    "casscf": {"closed": (778*2876, 83, 778),
               "mode": (778*2876, 93, 778),
               "gradient": (778*2876, 93, 778),
               "vc": (2876*83, 685, 778)},
    "white": {"spectral": (2876, 778*779//2, 2876)},
}


def parse(lines, stage):
    dims, rows, refs = {}, {}, {}
    events = Counter()
    for line in lines:
        if events['done'] and line.strip() and not line.strip().endswith('Z'):
            raise ValueError('Unexpected trailing message')
        fields = line.split()
        if not fields:
            continue
        marker = fields[0]
        if marker == 'BEGIN':
            name = fields[1]
            if name in dims or events['done']:
                raise ValueError('Repeated or misplaced operator')
            dims[name] = tuple(map(int, fields[2:]))
        elif marker == 'RESULT':
            _, name, mod, ref, out, err, *times = fields
            ref, out, err = map(float, (ref, out, err))
            mod = int(mod)
            times = list(map(float, times))
            if (not all(map(math.isfinite, [ref, out, err, *times])) or ref <= 0 or out <= 0
                    or err < 0 or len(times) != 3 or min(times) <= 0):
                raise ValueError('Invalid operator norm or timing')
            if name not in dims or mod not in MODES or (name, mod) in rows or events['done']:
                raise ValueError('Unknown or duplicate entry')
            if refs.setdefault(name, ref) != ref:
                raise ValueError('Reference changed during scan')
            scale = max(ref, out)
            limit = max(scale, 1.) * 1e-12
            rows[name, mod] = dict(
                operator=name, moduli=mod, backend='ozaki2' if mod else 'cuBLAS',
                reference_norm=ref, output_norm=out, difference_norm=err, relative=err/scale,
                limit=limit, failed=int(err > limit),
                abs_fallback=int(1e-12*scale < err <= limit),
                times_ms=times, median_ms=median(times))
        elif marker == 'DONE':
            if fields != ['DONE', stage]:
                raise ValueError('Unexpected stage')
            events['done'] += 1
    expected = {(name, mod) for name in STAGES[stage] for mod in MODES}
    if (events['done'] != 1 or dims != STAGES[stage] or set(rows) != expected
            or lines[-2:-1] != ['DONE ' + stage] or not lines[-1].endswith('Z')):
        raise ValueError('Incomplete stage')
    return [rows[name, mod] for name in dims for mod in MODES]


def hvp_summary(folder, stage, prefix):
    suffix = '.image' if stage == 'hvp' else '.response'
    data = json.loads((folder/(stage+'.json')).read_text())
    trials = ("mode", "gradient")
    if set(data) != set(trials):
        raise ValueError("Expected two HVP trials")
    events = (folder/(stage+'.txt')).read_text().splitlines()
    files = ["full", *HVP_LABELS]
    expected = ['WROTE '+name+'.'+label+suffix for name in trials for label in files]
    if (sorted(s for s in events if s.startswith('WROTE')) != sorted(expected)
            or events[-2:-1] != ['DONE '+stage] or not events[-1].endswith('Z')):
        raise ValueError("Incomplete HVP run")
    summary = {}
    for trial, record in data.items():
        if (record['dim'] != 64535 or not math.isfinite(record['rayleigh'])
                or not 0 < record[prefix+'norm'] < math.inf or set(record[prefix+'comparisons']) != set(HVP_LABELS)):
            raise ValueError('Incomplete HVP data')
        for mode, row in record[prefix+'comparisons'].items():
            scale = max(record[prefix+'norm'], row['norm'])
            limit = max(1., scale)*1e-12
            diff = row['difference_norm']
            if (not all(map(math.isfinite, row.values())) or row['norm'] <= 0 or diff < 0
                    or row['relative'] != diff/scale or row['threshold'] != limit
                    or row['failed'] != int(diff > limit) or row['vs_split_norm'] < 0
                    or row['abs_fallback'] != int(1e-12*scale < diff <= limit)):
                raise ValueError('Invalid HVP diagnostics '+trial+' '+mode)
            count = summary.setdefault(mode, dict(failed=0, abs_fallback=0, count=0))
            count['count'] += 1
            for key in ('failed', 'abs_fallback'):
                count[key] += row[key]
    return summary


def calibration_summary(folder):
    values = dict(item.split('=') for item in (folder/'reference.txt').read_text().split())
    for field in ('symmetric_pairs', 'auxiliary', 'sample_pairs', 'sample_elements', 'nonzero', 'mismatch'):
        values[field] = int(values[field])
    for field in ('reference_norm', 'difference_norm'):
        values[field] = float(values[field])
    if (values['symmetric_pairs'] != 778*777//2 or values['auxiliary'] != 2876
            or values['sample_pairs'] != 17 or values['sample_elements'] != 17*2876
            or not 0 < values['nonzero'] <= values['sample_elements']
            or not 0 <= values['mismatch'] <= values['sample_elements']
            or not 0 < values['reference_norm'] < math.inf
            or not 0 <= values['difference_norm'] <= max(values['reference_norm'], 1.)*1e-12):
        raise ValueError('Invalid input symmetry or host calibration')
    return values


def summarize(folder):
    rows = []
    for stage in STAGES:
        rows.extend(parse((folder/(stage+'.txt')).read_text().splitlines(), stage))
    summary = {}
    for mod in MODES:
        tests = [r for r in rows if r['moduli'] == mod]
        summary[str(mod)] = {key:sum(r[key] for r in tests) for key in ('failed', 'abs_fallback')}
        summary[str(mod)]['count'] = len(tests)
    return dict(reference="compensated FP64 products and additions",
                host_calibration=calibration_summary(folder),
                dimensions_mnk={k:v for group in STAGES.values() for k,v in group.items()},
                counters=summary, df_counters=hvp_summary(folder, 'hvp', 'df_'),
                hvp_counters=hvp_summary(folder, 'hvp', ''),
                response_counters=hvp_summary(folder, 'response', 'df_'),
                projected_counters=hvp_summary(folder, 'response', ''),
                results=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=Path(__file__).resolve().parent)
    parser.add_argument('--require', type=int, choices=MODES,
                        help='fail if the selected mode misses the fixed-operator tolerance')
    args = parser.parse_args()
    data = summarize(args.folder)
    print(json.dumps(data, indent=2, allow_nan=False))
    if args.require is not None and any(
            data[k][str(args.require)]['failed'] for k in data if k.endswith('counters')):
        raise SystemExit(1)
