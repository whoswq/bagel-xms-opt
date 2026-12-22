"""Re-audit all attempted molecule runs and extract memory and CI work."""
import argparse
from pathlib import Path
import re
from statistics import median
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'stable'))
from audit import case_report, read_run, trajectory
from settings import CASES, require, write_report


def capture(path, variant):
    text = (path / 'run.log').read_text()
    def fields(marker):
        lines = re.findall(r'^  ' + marker + r' (.*)$', text, re.M)
        require(len(lines) == 1, f'Missing or duplicated {marker}')
        return {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)\b', lines[0])}

    work = fields('CUDA_CI')
    mem = fields('CI_MEMORY')
    require(work['peak_bytes'] == max(mem.values()), 'Wrong restored high water mark')
    if variant in ('choice', 'limited', 'modest', 'floor', 'tight'):
        route = work['route'] = fields('CSF_ROUTE')
        require(route['mode'] in (1, 2, 3) and route['rows'] == work['rows']
                and route['roots'] == work['states'], 'Missing or inconsistent GPU CI decision')
        spare = min(route['free'], max(0, route['cap'] - route['live']))
        require(route['room'] == min(route['limit'], max(0, spare - route['reserve_df']))
                and route['budget'] + route['reserve'] == route['room'], 'Wrong CI budget')
        require((route['limit'] == 2**64 - 1) == (variant == 'choice'), 'Unexpected CI limit')
        if variant in ('limited', 'floor'):
            require(route['mode'] == 1, 'Wrong CSF control')
        variant = {1: 'auto', 2: 'pair', 3: 'split'}[route['mode']]
    got_graph = '  GUGA_GRAPH ' in text
    require(got_graph == (variant in ('graph', 'packed', 'pair', 'fast', 'split', 'guard', 'verify')), 'Wrong graph path')
    if got_graph:
        work['graph'] = fields('GUGA_GRAPH')
    if '  GUGA_MATRIX ' in text:
        require(variant in ('packed', 'pair'), 'Unexpected packed H')
        work['assembled'] = fields('GUGA_MATRIX')
    elif '  CUDA_CSF_MATRIX ' in text:
        require(variant == 'auto', 'Unexpected explicit H')
        work['assembled'] = fields('CUDA_CSF_MATRIX')
    else:
        work['assembled'] = None
    if 'route' in work and work['assembled']:
        a = work['assembled']
        payload = a.get('factor_bytes', 10*a['contributions'])
        total = payload + 14*a['nnz'] + 8*(work['rows']+1) + 4 + 8*work['rows']*work['states']
        require(total <= work['route']['budget'], 'Matrix exceeds planned budget')
        work['route']['matrix_bytes'] = total
    work['occupation'] = re.findall(r'CUDA_CI_OCCUPATION .*selected=(\w+)', text)
    if variant in ('verify', 'guard'):
        choice = fields('GUGA_OZ_SELECTED')
        require(choice['verify'] == (variant == 'verify'), 'Wrong Gram control')
        trials = []
        for line in re.findall(r'^  GUGA_OZ (.*)$', text, re.M):
            entry = dict(field.split('=') for field in line.split())
            trials.append({key: float(value) if key in ('fp64_us', 'oz_us', 'max_error')
                           else int(value) for key, value in entry.items()})
        calls = work['rdm'] if choice['verify'] else 1
        require([(x['call'], x['mods']) for x in trials] ==
                [(i+1, m) for i in range(calls) for m in (13, 14, 18)], 'Missing CRT trial')
        require(all(x['states'] == work['states'] and x['fp64_us'] > 0 and x['oz_us'] > 0
                    and x['max_error'] >= 0 and x['failed'] == (x['max_error'] > 1.e-12)
                    for x in trials), 'Invalid Gram check')
        if choice['mods']:
            require(not choice['verify'] and any(x['mods'] == choice['mods']
                    and x['max_error'] <= 1.e-13 and x['oz_us'] < x['fp64_us'] for x in trials),
                    'Unsafe Gram selection')
        work['ozaki'] = dict(**choice, trials=trials)
    return dict(**work, **mem)


def collect(source, variants, cases, cpu):
    data = {}
    for variant in variants:
        directory = source / ('runs-' + variant)
        data[variant] = {}
        for name in cases:
            if (name == 'rpsb6' and variant in ('implicit', 'packed', 'pair') or
                    name == 'dz' and variant in ('implicit', 'packed')):
                continue
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                tag = name + '-cpu'
                for reference in cpu.glob(tag + '*'):
                    (root / reference.name).symlink_to(reference)
                for run in directory.glob(name + '-gpu-*'):
                    (root / run.name).symlink_to(run)
                report, _ = case_report(root, name, CASES[name].repeats, compare_steps=True)
                data[variant][name] = report
                samples = []
                for key, info in report['runs'].items():
                    if key.startswith(tag):
                        continue
                    info['ci'] = capture(root / key, variant)
                    # Compare the same sample number to the ordinary GPU
                    # path as a diagnostic separate from CPU acceptance.
                    controls = [] if variant == 'auto' else [('auto', 'vs_auto')]
                    if variant in ('modest', 'tight'):
                        controls.append(('limited' if variant == 'modest' else 'floor', 'vs_limited'))
                    for other, field_name in controls:
                        control = source / ('runs-' + other) / key
                        if not control.is_dir():
                            continue
                        base, left = read_run(control, name, True)
                        _, right = read_run(root / key, name, True)
                        delta = info[field_name] = trajectory(left, right)
                        for field in ('states_Eh', 'gaps_Eh'):
                            delta[field] = max(abs(a - b) for a, b in zip(base[field], info[field], strict=True))
                    samples.append(info)
                if not samples:
                    continue
                report['medians'] = {
                    'ci_rdm_s': median(x['stages_s']['fci_rdm'] for x in samples),
                    **{k: median(x['ci'][k] for x in samples) for k in
                       ('before_peak', 'during_peak', 'peak_bytes', 'davidson_images', 'schur_images')},
                }
                print(variant, name, report['status'], report['gpu_steps'],
                      report['gpu_timing_s']['casscf_s'], report['medians'])
    return data


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--variants', nargs='+', default=['auto', 'implicit', 'graph', 'packed', 'pair'])
    ap.add_argument('--cases', nargs='+', choices=CASES, default=['watertz', 'naphthalene', 'dz', 'rpsb6'])
    ap.add_argument('--cpu', type=Path, help='Defaults to WORK/base')
    args = ap.parse_args()
    results = collect(args.work.resolve(), args.variants, args.cases,
                      (args.cpu or args.work / 'base').resolve())
    write_report(args.output, results)
    groups = [r for variants in results.values() for r in variants.values()]
    if not groups or not all(r['accuracy_ok'] for r in groups):
        sys.exit(1)
    if not all(r['performance_ready'] for r in groups):
        sys.exit(2)
