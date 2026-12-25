"""Single source for system selection and physical inputs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INPUTS = ROOT / 'examples/gpu'
LOCAL = ROOT / '.local/benchmarks'
SUITE = json.loads((INPUTS / 'suite.json').read_text())
CASES = SUITE['cases']
DEFAULT = tuple(name for name, case in CASES.items() if case['default'])
METHODS = SUITE['methods']
HF_METHODS = ('rhf', 'rohf')
RESPONSE_METHODS = ('casscf', 'xms-caspt2')
TASKS = ('energy', 'gradient', 'nac')
DPP = ROOT / 'tools/gpu/research/casscf/guga/dpp16'


def reference_method(name):
    return 'rohf' if CASES[name].get('nspin') else 'rhf'


def base(name):
    case = CASES[name]
    spec = json.loads((INPUTS / name / 'input.json').read_text())
    mol, hf, guess, cas = spec['bagel']
    spin = case.get('nspin', 0)
    title = 'rohf' if spin else 'hf'
    if ([x['title'] for x in spec['bagel']] != ['molecule', title, 'active_guess', 'casscf']
            or hf['charge'] != cas['charge'] or 'active' in cas
            or spin not in (0, 1) or hf.get('nopen', 0) != spin or cas['nspin'] != spin
            or not 0 < guess['nelec'] <= min(case['electrons'], 2 * guess['nact'])
            or (case['electrons'] - guess['nelec']) % 2 or guess['nelec'] % 2 != spin
            or not guess['targets'] or not mol['geometry']):
        raise ValueError(f'Invalid reference model for {name}')
    return spec


def select(names, method, tasks, backend):
    names = names or DEFAULT
    if len(set(names)) != len(names) or len(set(tasks)) != len(tasks):
        raise ValueError('Duplicate case or task')
    if any(t not in TASKS for t in tasks) or not tasks:
        raise ValueError('Unknown or empty task list')
    if method not in METHODS or (method not in RESPONSE_METHODS and set(tasks) != {'energy'}):
        raise ValueError('Analytic derivatives require casscf or xms-caspt2')
    jobs = []
    for name in names:
        case = CASES[name]
        if method in HF_METHODS and method != reference_method(name):
            raise ValueError(f'{name} requires {reference_method(name).upper()}')
        if case.get('nspin') and method not in HF_METHODS + RESPONSE_METHODS:
            raise ValueError(f'{method} does not support open-shell references')
        if 'capacity_method' in case:
            reference = method == 'casscf' and set(tasks) == {'energy'}
            capacity = (case.get('capacity_method') == method and backend == 'gpu'
                        and (set(tasks) == {'energy'} or (set(tasks) == set(TASKS)
                             and not case.get('capacity_energy_only'))))
            if len(names) != 1 or not (reference or capacity):
                raise ValueError(f'Run {name} separately using its supported GPU tasks')
        if not case['cpu'] and backend == 'cpu':
            raise ValueError(f'{name} is GPU only')
        for mode in ('cpu', 'gpu'):
            if backend in ('both', mode) and (mode == 'gpu' or case['cpu']):
                jobs.append((name, mode))
    return jobs
