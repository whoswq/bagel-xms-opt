"""Check shared-reference CPU/GPU CASSCF runs, including every root and pairwise gap."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark import check_energy, check_step_energy

if __package__:
    from .full_inputs import cases, inputs
else:
    from full_inputs import cases, inputs


def checks(cpu, gpu, *, intermediate=False):
    if not cpu or len(cpu) != len(gpu) or not all(math.isfinite(x) for x in cpu + gpu):
        raise ValueError('missing, unequal or nonfinite state energies')
    compare = check_step_energy if intermediate else check_energy
    result = {}
    for name, rows in [('states', [(i,) for i in range(len(cpu))]),
                       ('gaps', list(combinations(range(len(cpu)), 2)))]:
        def energy(e, indices):
            return e[indices[-1]] - (e[indices[0]] if len(indices) == 2 else 0.)

        values = [compare(energy(cpu, idx), energy(gpu, idx)) for idx in rows]
        errors = [v['error'] for v in values]
        result[name] = dict(count=len(rows), max_error_Eh=max(errors, default=0.),
                            worst=rows[errors.index(max(errors))] if rows else None,
                            abs_fallback=sum(v['abs_fallback'] for v in values),
                            failed=sum(v['failed'] for v in values))
    return result


def orbital_bytes(path):
    raw = path.read_bytes()
    if not raw:
        raise ValueError(f'empty file {path}')
    return raw


def verify_input(folder, blocks):
    if json.loads((folder / 'input.json').read_text()) != dict(bagel=blocks):
        raise ValueError(f'unexpected benchmark input in {folder}')


def update_times(log, macros, roots):
    # A rejected trust-region trial consumes a macro but skips both the
    # gradient print and the orbital update. Require an explicit rejection.
    events = re.findall(r'^STEP_RESULT (.*)$|^ +\* CASOPT (trust-region rejected step).*$', log, re.M)
    steps = [line.split() for line, rejected in events if not rejected]
    indices = [i for i, (_, rejected) in enumerate(events) if not rejected]
    if (len(events) != macros or indices[-1:] != [macros-1] or indices[:1] != [0]
            or [int(row[0]) for row in steps] != indices or any(len(row) != roots+1 for row in steps)):
        raise ValueError('incomplete step sequence')
    walls = re.findall(r'^MACRO_WALL (\d+) (\S+)$', log, re.M)
    if (not walls or [int(i) for i, _ in walls] != indices[:-1]
            or not all(0 < float(t) < math.inf for _, t in walls)):
        raise ValueError('incomplete orbital update timers')
    # Count printed micro iterations separately. A curvature check may
    # reject a trial before printing its residual.
    parts = re.split(r'^STEP_RESULT ', log, flags=re.M)[1:]
    return dict(first_Eh=list(map(float, steps[0][1:])), rejected=macros-len(indices),
                first_three_s=[float(t) for i, t in walls if int(i) < 3],
                first_three_residuals=[part.count('res :') for i, part in zip(indices[:-1], parts) if i < 3],
                update_mean_s=sum(float(t) for _, t in walls)/len(walls))


def profile_fields(log):
    # "semi" occurs twice, once as wall time and later as a sigma count.
    profile, = re.findall(r'\[CASOPT_PROF\](.*)', log)
    return dict(re.findall(r'(\w+)=([\d.]+)', profile.partition(' | sigmas(')[0]))


def parse_run(folder, backend, blocks, threads=8):
    verify_input(folder, blocks)
    log = (folder / 'run.log').read_text()
    timing = (folder / 'time.txt').read_text().split()
    if (len(timing) != 5 or timing[-1] != '0' or 'Second-order optimization converged.' not in log
            or f'using {threads} threads per process' not in log or 'Using the geometry in the archive file' not in log
            or 'Convergence not reached' in log):
        raise ValueError(f'failed run, wrong thread count or missing reference in {folder}')
    method, = re.findall(r'METHOD: CASSCF\s+([\d.]+)', log)
    stats = profile_fields(log)
    final, = re.findall(r'^CAS_FINAL (.*)$', log, re.M)
    iteration, rms, *values = map(float, final.split())
    roots = blocks[-1]['nstate']
    macros, micros = int(stats['macros']), int(stats['micros'])
    if (iteration != macros - 1 or len(values) != roots or not 0 <= rms < blocks[-1]['thresh']
            or not all(0 < float(t) < math.inf for t in (method, timing[0]))):
        raise ValueError(f'inconsistent final state in {folder}')
    gpu = re.findall(r'CUDA_CASSCF energies (.*)', log)
    if (backend == 'gpu' and (len(gpu) != 1 or list(map(float, gpu[0].split())) != values
                              or 'CUDA_CASSCF half_transforms=' not in log or ' match=0' in log
                              or re.search(r'CUDA_CAS_ERI .*failed=[1-9]', log))
            or backend == 'cpu' and 'CUDA_CASSCF' in log):
        raise ValueError(f'invalid CASSCF backend or mismatched result in {folder}')
    return dict(casscf_s=float(method), process_s=float(timing[0]), rss_KiB=int(timing[3]),
                macros=macros, micros=micros, gradient_rms=rms, final_Eh=values,
                **update_times(log, macros, roots),
                stages_s={k: float(stats[k]) for k in
                          ('setup', 'fci_xform', 'fci_rdm', 'fock_q', 'denom', 'micro', 'upd', 'semi')},
                device_micro_steps=sum(map(int, re.findall(r'CUDA_CAS_MICRO steps=(\d+)', log))),
                device_hessian_steps=sum(map(int, re.findall(r'CUDA_CAS_HESSIAN steps=(\d+)', log))))


def summarize(root, mol, method, source):
    blocks = inputs(mol, method)
    prep = root / 'prepare'
    verify_input(prep, blocks['prepare'])
    log = (prep / 'run.log').read_text()
    if 'SCF iteration converged.' not in log or 'using 8 threads per process' not in log:
        raise ValueError(f'invalid RHF preparation in {prep}')
    nao = int(re.search(r'Number of basis functions:\s*(\d+)', log)[1])
    naux = int(re.search(r'Number of auxiliary basis functions:\s*(\d+)', log)[1])
    runs = []
    coefficients = None
    sides = ('cpu', 'gpu')
    suffixes = sorted({f.name[3:] for f in root.iterdir() if re.fullmatch(r'(cpu|gpu)\d*', f.name)})
    if not suffixes:
        raise ValueError(f'no run folders in {root}')
    for suffix in suffixes:
        pair = {}
        for side in sides:
            folder = root / (side + suffix)
            raw = orbital_bytes(folder / 'initial.bin')
            if coefficients is not None and raw != coefficients:
                raise ValueError(f'initial orbitals differ in {root}')
            coefficients = raw
            pair[side] = parse_run(folder, side, blocks[side])
        for stage in ['first', 'final']:
            pair[stage] = checks(*(pair[side][stage+'_Eh'] for side in sides), intermediate=stage == 'first')
        runs.append(pair)
    seconds = {side: median(r[side]['casscf_s'] for r in runs) for side in sides}
    return dict(source=source, basis=mol['basis'], df_basis=mol['df_basis'], nao=nao, naux=naux,
                nstate=method['nstate'], nclosed=method['nclosed'], nact=method['nact'],
                archive_bytes=(prep / 'start.archive').stat().st_size, initial_bytes=len(coefficients),
                casscf_median_s=seconds, speedup=seconds['cpu']/seconds['gpu'], runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--include-reconstructed', action='store_true')
    args = parser.parse_args()
    results = {name: summarize(args.directory/name, mol, method, source)
               for name, mol, method, source in cases()
               if source.startswith('examples/') or args.include_reconstructed}
    print(json.dumps(results, indent=2, allow_nan=False))
