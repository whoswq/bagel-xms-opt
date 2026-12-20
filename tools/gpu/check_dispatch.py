"""Check RHF dispatch, CPU compatibility and invalid-input handling on built binaries."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

from benchmark import check_energy, parse


def run(binary, folder, mol, hf, error=None):
    # BAGEL catches exceptions in main(), so exit status alone is insufficient.
    result = subprocess.run([binary, '-i', json.dumps(dict(bagel=[mol, hf]))], cwd=folder,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            check=True, timeout=120)
    log = result.stdout
    if error:
        if 'EXCEPTION RAISED' not in log or error not in log or 'RHF_RESULT' in log:
            raise RuntimeError(f'Expected {error!r}\n{log[-1200:]}')
        return
    row = parse(log, False, False)
    if hf.get('compensated_df') and 'CPU RHF compensated DF reference' not in log:
        raise RuntimeError('Missing compensated DF provider')
    initial = re.findall(r'RHF_INITIAL energy=(\S+)', log)
    if initial:
        if len(initial) != 1 or not math.isfinite(float(initial[0])):
            raise RuntimeError('Invalid initial RHF energy')
        row['initial'] = float(initial[0])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cpu', type=Path)
    parser.add_argument('cuda', type=Path)
    parser.add_argument('water', type=Path, help='water.json from inputs.py')
    args = parser.parse_args()
    cpu, cuda = args.cpu.resolve(), args.cuda.resolve()
    mol, hf = json.loads(args.water.read_text())['bagel']
    hf['report_scf'] = True
    enabled = dict(mol, gpu=dict(enabled=True))
    checks = []
    with tempfile.TemporaryDirectory() as folder:
        for df in (True, False):
            molecule = mol.copy()
            if not df:
                molecule.pop('df_basis')
                molecule['basis'] = 'sto-3g'
            method = dict(hf, df=df)
            ref = run(cpu, folder, molecule, method)
            for opts in ({}, dict(gpu=dict(enabled=False, integrals=True, device=-1))):
                row = run(cuda, folder, dict(molecule, **opts), method)
                if (ref['iterations'] != row['iterations'] or ref['residual'] != row['residual']
                        or row['residual'] >= method['thresh']):
                    raise RuntimeError('CPU iteration history changed')
                checks.append(check_energy(ref['energy'], row['energy']))
            if df:
                # Use the CPU path in the CUDA build so an older CPU
                # compatibility binary can still serve as the baseline.
                stable = run(cuda, folder, molecule, dict(method, compensated_df=True))
                checks.append(check_energy(row['initial'], stable['initial']))
                checks.append(check_energy(row['energy'], stable['energy']))
            else:
                run(cuda, folder, molecule, dict(method, compensated_df=True), 'CPU DF-RHF')
        run(cpu, folder, enabled, hf, 'CPU build')
        run(cuda, folder, mol, dict(hf, _gpu=dict(enabled=True)), '_gpu is reserved')
        run(cuda, folder, mol, dict(hf, gpu=dict(enabled=True)), 'molecule block')
        run(cuda, folder, enabled, dict(hf, df=False), 'DF-RHF')
        run(cuda, folder, enabled, dict(hf, compensated_df=True), 'CPU reference only')
        run(cuda, folder, enabled, dict(hf, maxiter=0), 'positive maxiter')
        run(cuda, folder, enabled, dict(hf, maxiter=1), 'did not converge')
        run(cuda, folder, enabled, dict(hf, diis_size=0), 'diis_size')
        run(cuda, folder, enabled, dict(hf, charge=12), 'occupied space')
        for options, error in [
            (dict(pipeline=True, verify=True, ozaki2=True), 'gpu.pipeline'),
            (dict(metric_inverse='spectral'), 'requires gpu.pipeline=true'),
            (dict(pipeline=True, resident_scf=True, metric_inverse='fp64', adaptive_scf=True),
             'Native FP64 gpu.pipeline'),
            (dict(pipeline=True, resident_scf=True, metric_inverse='spectral'),
             'Native FP64 gpu.pipeline'),
            (dict(pipeline=True, resident_scf=False, metric_inverse='fp64'),
             'Native FP64 gpu.pipeline'),
            (dict(resident_scf=True), 'gpu.resident_scf'),
            (dict(integrals=False, df_storage='direct'), 'Direct DF'),
            (dict(df_storage='typo'), 'df_storage'),
            (dict(memory_fraction=0), 'memory_fraction'),
        ]:
            run(cuda, folder, dict(mol, gpu=dict(enabled=True, **options)), hf, error)
    summary = {key: sum(row[key] for row in checks) for key in ('failed', 'abs_fallback')}
    print(json.dumps(dict(comparisons=len(checks), **summary)))
    return int(summary['failed'] != 0)


if __name__ == '__main__':
    raise SystemExit(main())
