"""Compare matching TPE macro steps from short_probe.py solver logs."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import mean, median

if __package__:
    from .summary import compare_states, step_rows
else:
    from summary import compare_states, step_rows


def read_steps(log, count=3):
    states = step_rows(log, 'STEP_RESULT', count)
    rms = step_rows(log, 'STEP_RMS', count)
    rows = re.findall(r'^MACRO_WALL (\d+) (\S+)$', log, re.M)
    times = [float(t) for _, t in rows]
    if [int(i) for i, _ in rows] != list(range(count)) or not all(0 < t < math.inf for t in times):
        raise ValueError('invalid or missing macro times')
    parts = log.split('Convergence not reached!', 1)[0].split('\nSTEP_RMS ')[1:]
    micros = [s.count('res :') for s in parts]
    profile, = re.findall(r'\[CASOPT_PROF\].*', log)
    fields = dict(re.findall(r'(\w+)=([\d.]+)', profile))
    if (len(micros) != count or not all(micros) or sum(micros) != int(fields['micros'])
            or count != int(fields['macros'])):
        raise ValueError('inconsistent micro counts')
    ci = re.findall(r'NATIVE_CSF_FCI_DONE roots=2 iterations=(\d+) true_max_rms=(\S+) threshold=(\S+)', log)
    if len(ci) < count or any(float(val) != err or not 0 <= err <= float(limit)
                              for (_, val, limit), (_, err) in zip(ci, rms)):
        raise ValueError('missing or unconverged CI roots')
    result = dict(macro_s=times, warm_s=mean(times[1:]), micro_steps=micros, micro_s=float(fields['micro']),
                  ci_steps=[int(i) for i, _, _ in ci[:count]], states_Eh=states, rms=rms,
                  gpu_micro_steps=list(map(int, re.findall(r'CUDA_CAS_MICRO steps=(\d+)', log))))
    if result['gpu_micro_steps'] and result['gpu_micro_steps'] != micros:
        raise ValueError('incomplete resident micro solve')
    return result


def compare(before, after):
    if not before or len(before) != len(after):
        raise ValueError('expected paired logs')
    results = {}
    checks = []
    for name, files in [('before', before), ('after', after)]:
        runs = []
        for path in files:
            run = read_steps(path.read_text())
            run['log'] = path.name
            runs.append(run)
        results[name] = dict(runs=runs, macro_s=list(map(median, zip(*(r['macro_s'] for r in runs)))),
                             warm_s=median(r['warm_s'] for r in runs), micro_s=median(r['micro_s'] for r in runs))
    for ref, got in zip(results['before']['runs'], results['after']['runs']):
        if any(ref[k] != got[k] for k in ('micro_steps', 'ci_steps')):
            raise ValueError('different iteration counts')
        checks.append(compare_states(ref['states_Eh'], got['states_Eh']))
    results['paired_checks'] = checks
    results['warm_reduction_pct'] = 100*(1-results['after']['warm_s']/results['before']['warm_s'])
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('before', 'after'):
        parser.add_argument('--'+name, nargs='+', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.before, args.after), indent=2, allow_nan=False))
