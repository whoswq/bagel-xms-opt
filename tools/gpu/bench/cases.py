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
TASKS = ('energy', 'gradient', 'nac')
DPP = ROOT / 'tools/gpu/research/casscf/guga/dpp16'


def base(name):
    case = CASES[name]
    spec = json.loads((INPUTS / name / 'input.json').read_text())
    mol, hf, guess, cas = spec['bagel']
    if ([x['title'] for x in spec['bagel']] != ['molecule', 'hf', 'active_guess', 'casscf']
            or hf['charge'] != cas['charge'] or cas['nspin'] or 'active' in cas
            or not 0 < guess['nelec'] <= 2 * guess['nact']
            or (case['electrons'] - guess['nelec']) % 2 or guess['nelec'] % 2
            or not guess['targets'] or not mol['geometry']):
        raise ValueError(f'Invalid reference model for {name}')
    return spec


def select(names, method, tasks, backend):
    names = names or DEFAULT
    if len(set(names)) != len(names) or len(set(tasks)) != len(tasks):
        raise ValueError('Duplicate case or task')
    if any(t not in TASKS for t in tasks) or not tasks:
        raise ValueError('Unknown or empty task list')
    if method not in METHODS or (method not in ('casscf', 'xms-caspt2') and set(tasks) != {'energy'}):
        raise ValueError('Analytic derivatives require casscf or xms-caspt2')
    jobs = []
    for name in names:
        case = CASES[name]
        if not case['default']:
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
