"""Validate energy-only run folders and collect timings, precision and GPU counters.

Run with python3 -B energy_suite.py /path/to/energy-suite-1220. The input folders
contain input.json, run.log, time.txt, plus device.csv for GPU runs and hashes.txt
for the CPU jobs used for orbital replay. See energy_suite.md for conventions.
"""
import argparse
import csv
import json
import math
import re
from itertools import combinations
from pathlib import Path
from statistics import median

from full_summary import checks, digest, profile_fields

CASES = dict(ox='Oxazole SA8', dz='trans-Stilbene SA5', tz='trans-Stilbene SA2',
             t6='TPE 6-31G', ta='TPE aug-cc-pVDZ')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def physical(job):
    out = []
    for b in job:
        if b['title'] == 'save_ref':
            continue
        block = {k: v for k, v in b.items() if k not in ('gpu', 'probe_initial', 'probe_replay_gpu')}
        if 'csf_table' in block:
            block['csf_table'] = Path(block['csf_table']).name
        out.append(block)
    return out


def fields(log, name):
    lines = re.findall(r'^ *' + re.escape(name) + r' (.*)$', log, re.M)
    if not lines:
        return {}
    require(len(lines) == 1, f'multiple {name} lines')

    def numeric(v):
        try:
            return int(v) if v.isdigit() else float(v)
        except ValueError:
            return v

    return {k: numeric(v) for k, v in re.findall(r'(\w+)=(\S+)', lines[0])}


def read_run(folder, base):
    job = json.loads((folder / 'input.json').read_text())['bagel']
    log = (folder / 'run.log').read_text()
    times = (folder / 'time.txt').read_text().split()
    replay = job[0]['title'] == 'load_ref'
    gpu = 'gpu' in job[0] or 'probe_replay_gpu' in job[-1]
    require(len(times) == 5 and times[-1] == '0' and 'using 8 threads per process' in log
            and 'Second-order optimization converged.' in log and 'Convergence not reached' not in log
            and ' match=0' not in log and not re.search(r'CUDA_CAS_ERI .*failed=[1-9]', log), folder)
    require(physical(job[1:] if replay else job) == physical(base[2:] if replay else base), folder)
    require(gpu == ('-gpu-' in folder.name) == ('CUDA_CASSCF energies' in log), folder)
    if gpu and not replay:
        expected = dict(base[0]['gpu'])
        if 'inv-gpu' in folder.name:
            expected.update(reference_metric=False, metric_inverse='fp64')
        require(job[0]['gpu'] == expected, folder)
    methods = {k: float(v) for k, v in re.findall(r'METHOD: (\S+) +([\d.]+)', log)}
    profile = {k: float(v) for k, v in profile_fields(log).items()}
    macros, micros = int(profile.pop('macros')), int(profile.pop('micros'))
    result = dict(folder=folder.name, input_sha256=digest(folder / 'input.json'),
                  process_s=float(times[0]), rss_KiB=int(times[3]), methods_s=methods,
                  macros=macros, micros=micros, profile_s=profile)
    if replay:
        require('Using the geometry in the archive file' in log and 'HF' not in methods, folder)
        require(job[0]['file'] == '../' + folder.name[:2] + '-cpu-1/start' and
                job[-1]['probe_replay_gpu'].get('adaptive_precision') is True, folder)
    else:
        scf = fields(log, 'RHF_RESULT')
        require('SCF iteration converged.' in log and 0 <= scf['residual'] < job[1]['thresh'], folder)
        result.update(scf=scf, hf_cas_s=round(methods['HF'] + methods['CASSCF'], 3))
    cas, = re.findall(r'CUDA_CASSCF energies (.*)' if gpu else r'^CAS_FINAL \d+ \S+ (.*)', log, re.M)
    energies = list(map(float, cas.split()))
    roots = job[-1]['nstate']
    require(len(energies) == roots and all(map(math.isfinite, energies)), folder)
    opt = re.findall(r'^\s*(\d+) +0 +(-\d+\.\d+) +(\S+) +[\d.]+ *$', log, re.M)
    final = re.findall(r'^CAS_FINAL (\d+) (\S+) (.*)', log, re.M)
    if final:
        last, rms, values = final[-1]
        require(list(map(float, values.split())) == energies, folder)
    else:
        last, _, rms = opt[-1]
    require(int(last) == macros-1 and 0 <= float(rms) < job[-1]['thresh'], folder)
    fci = re.findall(r'NATIVE_CSF_FCI_DONE roots=(\d+) iterations=\d+ true_max_rms=(\S+) threshold=(\S+)', log)
    require(fci and all(int(n) == roots and 0 <= float(v) <= float(t) for n, v, t in fci), folder)
    result.update(states_Eh=energies, mean_Eh=math.fsum(energies)/roots, orbital_rms=float(rms),
                  fci_rms=float(fci[-1][1]), fci_limit=float(fci[-1][2]))
    if not replay:
        sub = {k: float(v) for k, v in re.findall(r'^ +- (.+?) +([\d.]+) *$', log.split('METHOD: HF')[0], re.M)}
        if gpu:
            metric = 'CPU reference metric' if job[0]['gpu']['reference_metric'] else 'CUDA metric inverse half'
            jk = list(map(float, re.findall(r'CUDA_JK seconds=(\S+)', log)))
            result['hf_s'] = dict(stv=sub['CUDA S, T and V'], metric=sub[metric],
                                  prepare=sub['CUDA 3-index and preparation'], startup=sub['CUDA SCF startup'],
                                  orthog=fields(log, 'CUDA_AO_ORTHOG')['seconds'],
                                  guess_jk=jk[0], iter_jk=math.fsum(jk[1:]))
            result['metric_backend'] = metric
        else:
            for item in ('Fock build', 'DIIS', 'Diag', 'Post process'):
                sub[item] = round(math.fsum(map(float, re.findall(r' o '+item+r' +([\d.]+)', log))), 3)
            result['cpu_s'] = sub
    if gpu:
        if folder.name.endswith('restore'):
            require('RESTORED_COEFFICIENTS ' in log, folder)
        tags = ('DF-RHF', 'RESIDENT_SCF', 'SCF_TRANSFERS', 'SCF_PRECISION', 'SCF_EXCHANGE', 'METRIC',
                'DF_EXPORT', 'PIPELINE', 'HANDOFF', 'CAS_RAW', 'CAS_HESSIAN', 'CAS_RAW_HITS',
                'CAS_ADAPTIVE', 'CAS_TRIAL', 'CAS_PROFILE', 'CAS_ERI', 'CI', 'CI_PRECISION',
                'CAS_BUDGET', 'CAS_DEVICE', 'CAS_PATH', 'CI_PLAN')
        result['counters'] = {k: v for k in tags if (v := fields(log, 'CUDA '+k if k=='DF-RHF' else 'CUDA_'+k))}
        ci = result['counters']['CI']
        require(ci['states'] == roots and ci['rdm'] >= macros, folder)
        result['ah_steps'] = sum(map(int, re.findall(r'CUDA_CAS_MICRO steps=(\d+)', log)))
        result['tr_steps'] = sum(map(int, re.findall(r'CUDA_CI_TR steps=(\d+) .* resident=1', log)))
        result['gems'] = sorted(set(re.findall(r'CUDA_CAS_GEMM .*selected=(\w+)', log)))
        result['precision_guards'] = re.findall(r'CUDA_CAS_PRECISION .*?reason=(\w+)', log)
        with (folder / 'device.csv').open() as f:
            records = [(int(r[1]), int(r[2]), float(r[3])) for r in csv.reader(f) if len(r)==4]
        result['sample'] = dict(count=len(records), max_MiB=max(r[0] for r in records),
                                mean_W=math.fsum(r[2] for r in records)/len(records),
                                mean_util=sum(r[1] for r in records)/len(records),
                                peak_W=max(r[2] for r in records), max_util=max(r[1] for r in records))
        if folder.name.endswith('diag'):
            result.update(stage_rhf=fields(log, 'STAGE_RHF'), stage_cas=fields(log, 'STAGE_CAS'))
            require(result['stage_rhf'] and result['stage_cas'], folder)
    steps = re.findall(r'^STEP_RESULT (\d+) (.*)$', log, re.M)
    if steps:
        result['macro_Eh'] = {i: list(map(float, row.split())) for i, row in steps}
    return result


def verify_cpu(cpu, gpu, compare_hf=True):
    out = checks(cpu['states_Eh'], gpu['states_Eh'])
    if compare_hf:
        out['rhf'] = checks([cpu['scf']['energy']], [gpu['scf']['energy']])['states']
    return out


def trajectory(cpu, gpu):
    ref, test = cpu['macro_Eh'], gpu['macro_Eh']
    rows = []
    for i in sorted(ref.keys() & test.keys(), key=int):
        if int(i) < min(cpu['macros'], gpu['macros'])-1:
            rows.append(checks(ref[i], test[i], intermediate=True))
    return {k: dict(steps=len(rows), flagged_steps=sum(bool(r[k]['failed']) for r in rows),
                    max_error_Eh=max(r[k]['max_error_Eh'] for r in rows))
            for k in ('states', 'gaps')}


def orbital_hash(path):
    hashes = [row.split()[0] for row in path.read_text().splitlines()]
    require(len(hashes) == 2 and len(hashes[0]) == 64 and hashes[0] == hashes[1], path)
    return hashes[0]


def flatten(run):
    return dict(process_s=run['process_s'], hf_cas_s=run['hf_cas_s'], rhf_s=run['methods_s']['HF'],
                casscf_s=run['methods_s']['CASSCF'], scf=run['scf']['iterations'], macros=run['macros'],
                micros=run['micros'], orbital_rms=run['orbital_rms'], fci_rms=run['fci_rms'],
                **{f'cas_{k}_s': v for k, v in run['profile_s'].items()},
                **{f'hf_{k}_s': v for k, v in run.get('hf_s', {}).items()})


def collect(path, key):
    base = json.loads((path / (key+'-gpu-1/input.json')).read_text())['bagel']
    require([b['title'] for b in base] == ['molecule', 'hf', 'casscf'], key)
    cpu = read_run(path / (key+'-cpu-1'), base)
    runs = [read_run(path / (key+'-gpu-'+str(i)), base) for i in range(1, 4)]
    diag = read_run(path / (key+'-gpu-diag'), base)
    controls = {'detail': diag, 'coefficients': read_run(path / (key+'-gpu-restore'), base)}
    sha = orbital_hash(path / (key+'-gpu-restore/hashes.txt'))
    if key in ('ox', 't6', 'ta'):
        controls['archive'] = read_run(path / (key+'match-gpu-1'), base)
        require(orbital_hash(path / (key+'-cpu-1/hashes.txt')) == sha, key)
    if base[0]['gpu']['reference_metric']:
        controls['metric'] = read_run(path / (key+'inv-gpu-1'), base)
        require(controls['metric']['counters']['SCF_EXCHANGE']['verify_moduli'] == 14, key)
    for kind, run in controls.items():
        run['check'] = verify_cpu(cpu, run, kind not in ('archive', 'coefficients'))
        if 'macro_Eh' in run:
            run['trajectory'] = trajectory(cpu, run)
    for run in runs:
        run['check'] = verify_cpu(cpu, run)
        require(run['ah_steps'] + run['tr_steps'] == run['micros'], run['folder'])
    stats = {item: dict(max_error_Eh=max(r['check'][item]['max_error_Eh'] for r in runs),
                        **{k: sum(r['check'][item][k] for r in runs)
                           for k in ('count', 'abs_fallback', 'failed')})
             for item in ('rhf', 'states', 'gaps')}
    rows = list(map(flatten, runs))
    med = {k: median(row[k] for row in rows) for k in rows[0]}
    med['peak_MiB'] = max(r['sample']['max_MiB'] for r in runs)
    med['wall_speedup'] = cpu['process_s']/med['process_s']
    med['cas_speedup'] = cpu['methods_s']['CASSCF']/med['casscf_s']
    return dict(system=CASES[key], input=base, cpu_orbital_sha256=sha, cpu=cpu,
                gpu_runs=runs, gpu_summary=med, precision=stats, controls=controls)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def energies(run):
    yield 'RHF', run['scf']['energy']
    yield 'SA_mean', run['mean_Eh']
    for i, state in enumerate(run['states_Eh']):
        yield f'E{i}', state
    for i, j in combinations(range(len(run['states_Eh'])), 2):
        yield f'E{j}-E{i}', run['states_Eh'][j] - run['states_Eh'][i]


def export(suite, output):
    rows, deltas = [], []
    for case in suite.values():
        mol, _, cas = case['input']
        occ = case['gpu_runs'][0]['counters']['RESIDENT_SCF']['nocc']
        info = dict(system=case['system'], nstate=cas['nstate'], active_electrons=2*(occ-cas['nclosed']),
                    active_orbitals=cas['nact'], basis=mol['basis'], df_basis=mol['df_basis'])
        case['model'] = info
        ref = dict(energies(case['cpu']))
        for run in [case['cpu'], *case['gpu_runs']]:
            row = dict(**info, run=run['folder'], **flatten(run), peak_MiB=run.get('sample', {}).get('max_MiB'),
                       rhf_Eh=run['scf']['energy'], mean_Eh=run['mean_Eh'])
            row.update({f'E{i}_Eh': v for i, v in enumerate(run['states_Eh'])})
            for label, val in run.get('check', {}).items():
                for k in ('max_error_Eh', 'failed', 'count'):
                    row[label+'_'+k] = val[k]
            rows.append(row)
            if 'check' in run:
                for label, value in energies(run):
                    delta = value-ref[label]
                    deltas.append(dict(**info, run=run['folder'], quantity=label, cpu_Eh=ref[label],
                                       gpu_Eh=value, gpu_minus_cpu_Eh=delta, abs_error_Eh=abs(delta)))
    (output / 'energy_suite.json').write_text(json.dumps(suite, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    write_csv(output / 'energy_suite.csv', rows)
    write_csv(output / 'energy_differences.csv', deltas)


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('folder', type=Path)
    arg.add_argument('--output', type=Path, default=Path(__file__).parent)
    args = arg.parse_args()
    export({k: collect(args.folder, k) for k in CASES}, args.output)
