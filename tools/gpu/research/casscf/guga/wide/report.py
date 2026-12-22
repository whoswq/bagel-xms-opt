"""Audit the streamed single-GPU SA3 run. A host-CI prefix is not a final reference."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from full_summary import checks, profile_fields, update_times

template = here.parents[1] / 'exploratory/scale/inputs/stilbene14.json'


def require(valid, message):
    if not valid:
        raise ValueError(message)


def input_for(directory, adaptive=False, tight=False, *, source=template):
    require(not (adaptive and tight), 'Separate adaptive and tight tests')
    inputs = json.loads((directory / 'input.json').read_text())
    for block in inputs['bagel']:
        if 'csf_table' in block:
            block['csf_table'] = Path(block['csf_table']).name
    expected = json.loads(source.read_text())
    if adaptive:
        expected['bagel'][-1]['casscf_opt']['adaptive_fci_thresh'] = True
    if tight:
        expected['bagel'][-1].update(thresh=1.e-10,thresh_fci=1.e-10,thresh_micro=1.e-10)
    require(inputs == expected, 'Unexpected molecular input')
    return inputs['bagel'][-1]


def values(row):
    x = list(map(float, row.split()))
    require(len(x) == 3 and all(map(math.isfinite, x)), 'Three finite state energies required')
    return x


def once(regex, text):
    result, = re.findall(regex, text, re.M)
    return result


def collect(folder, reference, adaptive=False, tight=False, *, source=template):
    settings = input_for(folder, adaptive, tight, source=source)
    hf, = (b for b in json.loads(source.read_text())['bagel'] if b['title']=='hf')
    hf_threshold = hf['thresh']
    ci_threshold = settings.get('thresh_fci',1.e-8)
    meta = json.loads((folder / 'capacity.json').read_text())
    log = (folder / 'run.log').read_text()
    require(meta['exit_code'] == 0 and meta['converged'] and not meta['fallback'] and
            not meta['exception'] and 'using host CI' not in log and 'Convergence not reached' not in log,
            'Missing convergence or GPU CI')
    require('SCF iteration converged.' in log and 'CUDA_RESIDENT_SCF' in log and
            'Second-order optimization converged.' in log, 'Missing solver markers')
    rhf, error, iterations = once(r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)', log)
    require(math.isfinite(float(rhf)) and 0 <= float(error) < hf_threshold, 'RHF did not converge')
    final, grad, energies = once(r'^CAS_FINAL (\d+) (\S+) (.*)$', log)
    states = values(energies)
    require(values(once(r'CUDA_CASSCF energies (.*)$', log)) == states, 'Inconsistent final energies')
    profile = profile_fields(log)
    macros = int(profile['macros'])
    require(int(final)+1 == macros <= settings['maxiter'] and 0 <= float(grad) < settings['thresh'],
            'Orbital stopping test failed')
    timing = update_times(log, macros, 3)
    ci = re.findall(r'NATIVE_CSF_FCI_DONE roots=(\d+) iterations=(\d+) true_max_rms=(\S+) threshold=(\S+)', log)
    limit = 1.e-6 if adaptive else ci_threshold
    require(len(ci) > macros and all(int(r) == 3 and 0 <= float(x) <= float(t) <= limit and float(t)>0
                                      for r, _, x, t in ci), 'Incomplete or unconverged CI')
    require('CASOPT_ORBITAL_EXTRAPOLATION' not in log, 'Unexpected extrapolation')
    require(all(float(ci[i][-1])<=ci_threshold for i in (0,-2,-1)), 'Missing strict final CI')
    require(('adaptive_fci_thresh=on' in log)==adaptive, 'Wrong adaptive setting')
    ci_checks = [dict(iterations=int(it), rms=float(x), threshold=float(t)) for _, it, x, t in ci]
    energies = {int(i): values(row) for i, row in re.findall(r'^STEP_RESULT (\d+) (.*)$', log, re.M)}
    trajectory = [dict(macro=int(i), states_Eh=energies[int(i)], orbital_rms=float(a), ci_rms=float(b))
                  for i, a, b in re.findall(r'^STEP_RMS (\d+) (\S+) (\S+)', log, re.M)]
    require(len(trajectory) == len(energies) and trajectory[-1]['states_Eh'] == states and
            trajectory[-1]['orbital_rms'] == float(grad) and 0 <= trajectory[-1]['ci_rms'] <= ci_threshold,
            'Incomplete macro trajectory')
    stages = {tag: once(r'^  ' + tag + r' (.+)$', log) for tag in
              ['WIDE_RESERVE', 'WIDE_SIGMA', 'GUGA_GRAPH', 'CUDA_CI_PLAN', 'CUDA_CI_SIGMA',
               'CUDA_CI_OCCUPATION', 'CUDA_CI_GRAM', 'CUDA_CI', 'CI_MEMORY']}
    work = dict(re.findall(r'(\w+)=(\d+)\b', stages['CUDA_CI']))
    require(int(work['rows']) == 2760615 and int(work['states']) == 3 and int(work['rdm']) >= macros
            and int(work['solves']) > 0 and int(work['davidson_images']) > 0, 'Incomplete GPU CI')
    result = dict(input=source.name, threads=len(meta['config']['cpus']), gpu_count=1, weights=[1/3]*3,
                  rhf_Eh=float(rhf), rhf_rms=float(error), rhf_iterations=int(iterations),
                  states_Eh=states, average_Eh=math.fsum(states)/3, orbital_rms=float(grad),
                  gaps_Eh={f'S{j}-S{i}': states[j]-states[i] for i, j in combinations(range(3), 2)},
                  observed_device_MiB=meta['observed_peak_gpu_MiB'], observed_host_KiB=meta['observed_peak_rss_KiB'],
                  elapsed_s=meta['elapsed_s'], casscf_s=float(once(r'METHOD: CASSCF\s+(\S+)', log)),
                  profile=profile, gpu=stages, timing=timing, ci_checks=ci_checks, steps=trajectory,
                  independent_cpu_final=None)
    if adaptive:
        result['adaptive_fci_thresh'] = True
    if tight:
        result['thresholds'] = {k:settings[k] for k in ('thresh','thresh_fci','thresh_micro')}
    if '  CSF_MAP ' in log:
        result['map'] = once(r'^  CSF_MAP (.+)$', log)
    if '  DAV_RECYCLE ' in log:
        result['recycle'] = once(r'^  DAV_RECYCLE (.+)$', log)
    if reference:
        input_for(reference, source=source)
        old = (reference / 'run.log').read_text()
        require('using host CI' in old and 'CAS_FINAL' not in old, 'Expected mixed-backend prefix')
        first = values(once(r'^STEP_RESULT 0 (.*)$', old))
        result['mixed_first_macro'] = dict(states_Eh=first,
            wall_s=float(once(r'^MACRO_WALL 0 (\S+)', old)),
            differences=checks(first, trajectory[0]['states_Eh'], intermediate=True))
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path)
    ap.add_argument('--mixed', type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--adaptive', action='store_true')
    mode.add_argument('--tight', action='store_true')
    args = ap.parse_args()
    print(json.dumps(collect(args.run, args.mixed, args.adaptive, args.tight), indent=2, allow_nan=False))
