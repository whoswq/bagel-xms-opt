#!/usr/bin/env python3
"""Generate and validate the compensated CPU TPE SA3-CAS(10,10) reference."""
import argparse
import csv
import json
import struct
import math
from pathlib import Path
import re
import sys

CAS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CAS/'sa3/gpu'))
from report import energies, one, read_snapshots, trajectory

ACTIVE = [80, 83, 86, 87, 88, 104, 109, 111, 112, 113]
CPU_D = json.loads((CAS/'abcd/results.json').read_text())['runs']['cpu-D']


def orbitals(frame, active):
    """Reference::set_active copies whole columns in closed, active, virtual order."""
    if len(frame) != 778 * 778 * 8:
        raise ValueError('Unexpected RHF orbital dimensions')
    idx = [i for i in range(1, 89) if i not in active] + active
    idx += [i for i in range(89, 779) if i not in active]
    if len(idx) != len(set(idx)) or len(idx) != 778:
        raise ValueError('Invalid active orbitals')
    return b''.join(frame[(i-1)*778*8:i*778*8] for i in idx)


def prepare(root):
    base = root/'abcd-1220/rhf'
    mol, hf, cas = json.loads((CAS/'sa3/gpu/expanded/input.json').read_text())['bagel']
    mol.pop('gpu')
    hf['compensated_df'] = True
    if (json.loads((base/'cpu-high.json').read_text())['bagel'] != [mol, hf] or
            (cas['nspin'], cas['nclosed'], cas['nact'], cas['nstate'], cas['active']) !=
            (0, 83, 10, 3, ACTIVE)):
        raise ValueError('Different molecular inputs, active space or RHF settings')
    log = (base/'cpu-high.log').read_text()
    e, r, n = one(r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)', log)
    if ((base/'cpu-high.exit').read_text().strip() != 'exit=0' or
            'CPU RHF compensated DF reference (spectral, CPU eigensolver)' not in log or
            'SCF iteration converged.' not in log or 'EXCEPTION' in log or
            float(e) != CPU_D['rhf_energy'] or float(r) != CPU_D['rhf_residual'] or
            not 0 <= float(r) < hf['thresh'] or
            not 0 < int(n) <= hf['maxiter']):
        raise ValueError('Incomplete or incorrect CPU D reference')
    mo = base/'cpu-high.bin'
    if mo.stat().st_size != 778*778*8:
        raise ValueError('RHF orbitals differ from CPU D')
    table = root/'cas-all-1219/tables/cas10-10.bgcsf'
    with table.open('rb') as stream:
        header = stream.read(32)
    if header != struct.pack('<8s3Q', b'BGCSF01\n', 10, 5, 5):
        raise ValueError('Different singlet CSF table')
    rhf = dict(energy_Eh=float(e), residual=float(r), iterations=int(n), thresh=hf['thresh'],
               compensated_df=True, wall_s=float((base/'cpu-high.time').read_text().split()[0]),
               source=mo.name)
    mol['abcd_defer'] = True
    cas.update(csf_table=str(table), abcd_spectral=True, abcd_mo=str(mo), abcd_energy=float(e))
    return dict(bagel=[mol, cas]), rhf


def validate(run, data):
    """Require a complete standalone CPU stage before using any of its energies."""
    cas = data['bagel'][-1]
    log = (run/'run.log').read_text()
    if ((run/'exit.txt').read_text().strip() != '0' or
            json.loads((run/'input.json').read_text()) != data or 'EXCEPTION' in log or
            'Second-order optimization converged.' not in log or 'CUDA_CI' in log or
            'ABCD_METRIC side=cpu rank=2874 naux=2876 method=spectral_split' not in log):
        raise ValueError('Missing CPU convergence or changed input')
    if 'ABCD_WHITE ' not in log or 'ABCD_INPUT n=778 naux=2876' not in log:
        raise ValueError('Missing CPU DF record')
    frame = Path(cas['abcd_mo']).read_bytes()
    if ('ABCD_MO ' not in log or
            orbitals(frame, cas['active']) != (run/'initial.bin').read_bytes()):
        raise ValueError('Unexpected initial orbitals or orbital ordering')
    rows = trajectory(log)
    if read_snapshots(run, cas, rows) != 778:
        raise ValueError('Unexpected basis')
    index, rms, *before = one(r'CAS_FINAL (\d+) (\S+) (\S+) (\S+) (\S+)', log)
    macros, micros, *after = one(
        r'ABCD_FINAL macro=(\d+) micro=(\d+) energy0=(\S+) energy1=(\S+) energy2=(\S+)'
        r' gap=(\S+) gap20=(\S+) gap21=(\S+)', log)
    last = energies(before)
    semi = energies(after[:3])
    if list(semi.values())[3:] != list(map(float, after[3:])):
        raise ValueError('Inconsistent gaps after semicanonicalization')
    ci_rms = rows[-1]['ci_rms']
    ci_tol = cas.get('thresh_fci', cas['thresh'])
    ci = re.findall(r'NATIVE_CSF_FCI_DONE roots=3 iterations=\d+ true_max_rms=(\S+) threshold=(\S+)', log)
    active_ci_tol = float(ci[-2][1])
    semi_rms, semi_tol = map(float, ci[-1])
    if (int(index) + 1 != int(macros) or not len(rows) == int(macros) <= cas['maxiter'] or
            len(ci) < len(rows)+1 or
            any(not 0 <= float(x) <= float(y) < math.inf for x, y in ci) or
            sum(row['micro'] for row in rows) != int(micros) or
            not 0 <= float(rms) < cas['thresh'] or not 0 <= ci_rms <= active_ci_tol <= ci_tol or
            float(ci[-2][0]) != ci_rms or not 0 <= semi_rms <= semi_tol <= ci_tol or
            rows[-1]['orbital_rms'] != float(rms) or rows[-1]['rejected'] or
            any(last[k] != rows[-1][k] for k in last)):
        raise ValueError('Inconsistent final macro, missing states or unconverged CI')
    wall, rss = (run/'run.time').read_text().split()
    if not math.isfinite(float(wall)) or float(wall) <= 0:
        raise ValueError('Invalid timing')
    profile = one(r'\[CASOPT_PROF\] ([^\n]+)', log)
    info = dict(macros=int(macros), micros=int(micros), orbital_rms=float(rms), ci_rms=ci_rms,
                thresh=cas['thresh'], thresh_fci=ci_tol, energies_Eh=list(map(float, before)),
                last_effective_thresh_fci=active_ci_tol, after_semi_ci_rms=semi_rms,
                gaps_Eh={k: v for k,v in last.items() if k.startswith('gap')},
                after_semi_Eh=semi, wall_s=float(wall), peak_host_KiB=int(rss),
                rejected=sum(row['rejected'] for row in rows),
                df_prepare_s=float(one(r'ABCD_PREPARE seconds=(\S+)', log)),
                cpu_threads=int(one(r'using (\d+) threads per process', log)),
                method_s=float(one(r'\* METHOD: CASSCF\s+([\d.]+)', log)),
                profile_s={k: float(v) for k,v in re.findall(r'(\w+)=([.\d]+)s\b', profile)},
                table=Path(cas['csf_table']).name)
    return info, rows


def refine(data, run, initial, tol):
    # The first run already put the active MOs in columns 84..93.
    cas = data['bagel'][-1]
    cas.update(active=list(range(84, 94)), abcd_mo=str((run/'final.bin').resolve()),
               abcd_energy=sum(initial['energies_Eh'])/3, thresh=tol, thresh_fci=1e-13)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--input', action='store_true', help='Emit input for the CPU driver')
    action.add_argument('--run', type=Path, help='Audit a completed CPU driver run')
    parser.add_argument('--previous', type=Path, help='Start the tight refinement at this first solution')
    parser.add_argument('--refine-tol', type=float, choices=[1e-12, 5e-12], default=5e-12,
                        help='Refinement orbital tolerance, default 5e-12')
    parser.add_argument('--csv', type=Path, help='Write the individual macro steps from the CPU stages')
    args = parser.parse_args()
    if args.input and args.csv:
        parser.error('--csv requires --run')
    data, rhf = prepare(args.root.resolve())
    result = dict(case='TPE SA3-CAS(10,10) aug-cc-pVDZ', active=ACTIVE, rhf=rhf)
    stages = {}
    if args.previous:
        result['initial_casscf'], stages['initial'] = validate(args.previous, data)
        refine(data, args.previous, result['initial_casscf'], args.refine_tol)
    if args.input:
        print(json.dumps(data, indent=2, allow_nan=False), end='')
    else:
        stage = 'refine' if args.previous else 'initial'
        result['casscf'], stages[stage] = validate(args.run, data)
        if args.csv:
            fields = ['stage', 'iter', 'E0', 'E1', 'E2', 'orbital_rms', 'ci_rms', 'micro', 'rejected']
            with args.csv.open('x', newline='') as stream:
                output = csv.DictWriter(stream, fields, extrasaction='ignore', lineterminator='\n')
                output.writeheader()
                for name, rows in stages.items():
                    output.writerows(dict(stage=name, **row) for row in rows)
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
