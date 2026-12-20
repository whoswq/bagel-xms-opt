"""Summarize isolated TPE tests. Pass only candidates intended to pass the gate."""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import ENERGY_ATOL_EH, check_energy, check_step_energy, parse, scf_retries


def summarize(path, reference, threshold=1e-12, rtol=None):
    log = path.read_text()
    row = parse(log, True, False)
    # Temporary research buffers are not included in the production memory counter.
    tracked = row.pop('peak_df_bytes')
    match = re.search(r'^real\s+(\d+)m([\d.]+)s', log, re.MULTILINE)
    if match:
        row['wall_seconds'] = 60*int(match[1])+float(match[2])
    row['preparation_seconds'] = float(re.search(r'CUDA 3-index and preparation\s+([\d.]+)', log)[1])
    for obj in ['H', 'J', 'K']:
        errors = [float(x) for x in re.findall(rf'GPU_CHECK {obj} error=(\S+)',log)]
        if errors:
            row[f'max_{obj}_norm_error'] = max(errors)
    production = re.search(r'CUDA Ozaki II GEMMul8 (\S+) moduli=(\d+)/(\d+)/(\d+)', log)
    if production:
        row['gemmul8'] = production[1]
        row['int8_steps'] = log.count('CUDA_JK seconds=')
        row['scf_retries'] = scf_retries(log)
        if row['int8_steps'] != row['iterations'] + row['scf_retries'] + 1:
            raise ValueError('incomplete Ozaki II TPE run or missing profile')
        row['moduli'] = list(map(int, production.groups()[1:]))
        row['peak_df_bytes'] = tracked
        if 'GPU_CHECK H ' in log:
            for obj in ('H', 'J', 'K'):
                if log.count(f'GPU_CHECK {obj} ') != row['iterations'] + 1:
                    raise ValueError(f'incomplete {obj} comparison including the initial guess')
    plan = re.search(r'CUDA_PIPELINE (.*)', log)
    if plan:
        fields = dict(token.split('=', 1) for token in plan[1].split())
        row['pipeline'] = {key: (float(value) if key.endswith('_GBs') else int(value))
                           for key, value in fields.items()}
        row['budget_bytes'] = int(re.search(r'CUDA DF-RHF .*?budget_bytes=(\d+)', log)[1])
        if tracked is None or tracked > row['budget_bytes']:
            raise ValueError('missing peak or GPU memory budget exceeded')
        caches = re.findall(r'CUDA_CODEC rank=(\d+) cached_aux=(\d+) code_bytes=(\d+)'
                            r'(?: encoded_ld=(\d+))?(?: fused_cols=(\d+))?', log)
        if not caches:
            raise ValueError('missing Ozaki II cache counters')
        row['occupied_rank'], row['cached_aux'], row['code_bytes'] = map(int, caches[-1][:3])
        if caches[-1][3]:
            row['encoded_ld'] = int(caches[-1][3])
        if caches[-1][4]:
            row['fused_cols'] = int(caches[-1][4])
        # Omit the fractional guess and the first occupied build (cold cache).
        warm = [float(x) for x in re.findall(r'CUDA_JK seconds=(\S+)', log)][2:]
        if warm:
            row['warm_jk_mean_ms'] = sum(warm)*1000/len(warm)
    metric = re.search(r'(?:CPU reference metric|CUDA metric inverse half)\s+([\d.]+)', log)
    if metric:
        row['metric_seconds'] = float(metric[1])
    wait = re.search(r'CUDA metric wait and SCF setup\s+([\d.]+)', log)
    if wait:
        row['metric_wait_seconds'] = float(wait[1])
    if 'CUDA projected Cholesky rejected' in log:
        row['metric_fallback'] = True
    solver = re.search(r'CUDA_METRIC (.*)', log)
    if solver:
        fields = dict(token.split('=', 1) for token in solver[1].split())
        row['metric_inverse'] = {
            key: value if key in ('source', 'method') else int(value) if key in ('n', 'removed') else float(value)
            for key, value in fields.items()
        }
    result = check_energy(reference, row['energy'])
    if rtol is not None:
        row['relative_diagnostic'] = check_step_energy(reference, row['energy'], rtol)
    row['energy_error'] = result['error']
    row['relative_energy_error'] = result['error'] / max(abs(reference), abs(row['energy']), sys.float_info.min)
    row['abs_fallback'] += result['abs_fallback']
    row['failed'] += result['failed'] + int(row['residual'] >= threshold)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cpu_log',type=Path)
    p.add_argument('logs',type=Path,nargs='+')
    p.add_argument('--threshold', type=float, default=1e-12, choices=(1e-11, 1e-12))
    p.add_argument('--energy-rtol', type=float, choices=(1e-12, 1e-10),
                   help='also report the historical relative diagnostic, independent of acceptance')
    args = p.parse_args()
    cpu_log = args.cpu_log.read_text()
    ref = parse(cpu_log,False,False)
    if ref['residual'] >= args.threshold:
        p.error('CPU not converged to requested threshold')
    results = {}
    for path in args.logs:
        try:
            results[path.name] = summarize(path,ref['energy'],args.threshold,args.energy_rtol)
        except (ValueError,TypeError) as exc:
            results[path.name] = dict(failed=1,abs_fallback=0,reason=str(exc))
    summary = dict(cpu_energy=ref['energy'], cpu_residual=ref['residual'],
                   cpu_iterations=ref['iterations'], threshold=args.threshold, energy_atol_Eh=ENERGY_ATOL_EH,
                   diagnostic_rtol=args.energy_rtol, runs=results)
    print(json.dumps(summary, indent=2))
    return int(any(r['failed'] for r in results.values()))


if __name__ == '__main__':
    raise SystemExit(main())
