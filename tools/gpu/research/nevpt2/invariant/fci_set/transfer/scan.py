"""Three fixed, external SA2 scans using the archived CPU BAGEL build."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as prep
import solve
from prepare import np, require, save
import pyscf

RADII = {
    'Li2': (2.3, 2.7, 3.1, 3.5),
    'BH3': (1.05, 1.18, 1.32, 1.48),
    'LiH2plus': (1.5, 1.8, 2.2, 2.6),
}
SHIFT = .2
ORDERS = {'balanced': 'balanced', 'full': None}
S = 100.


def job(species, r):
    inputs = prep.reference('lih')
    mol, hf, cas, _ = inputs['bagel']
    if species == 'Li2':
        xyz = [('Li', 0., 0., 0.), ('Li', 0., 0., r)]
        mol.update(basis='sto-3g')
        cas.update(nclosed=2, nact=2)
    elif species == 'BH3':
        xyz = [('B', 0., 0., 0.)]
        for angle, ratio in [(0, 1.), (118, 1.04), (244, .97)]:
            t = math.radians(angle)
            xyz.append(('H', 0., r * ratio * math.sin(t), r * ratio * math.cos(t)))
        mol.update(basis='sto-3g', df_basis='cc-pvdz-jkfit')
        cas.update(nclosed=2, nact=4)
    elif species == 'LiH2plus':
        xyz = [('Li', 0., .15, r), ('H', 0., -.375, 0.), ('H', 0., .375, 0.)]
        mol.update(basis='6-31g')
        hf.update(charge=1)
        cas.update(charge=1)
    else:
        raise ValueError(species)
    mol['geometry'] = [dict(atom=a, xyz=vec) for a, *vec in xyz]
    return inputs


def plan():
    return [dict(key=f'{species}-{i}', species=species, length_A=r, job=job(species, r))
            for species, radii in RADII.items() for i, r in enumerate(radii, 1)]


def archived_build(build):
    """Check the linked historical binaries; do not attribute them to the present source."""
    meta = json.loads((build / 'cases/build.json').read_text())
    flags = (build / 'bagel_config.h').read_text()
    require('#define COMPILE_SMITH ' in flags and not re.search(r'^#define .*CUDA', flags, re.M),
            'CPU SMITH build required')
    for name in ['BAGEL', 'xms_probe']:
        libs = subprocess.check_output(['ldd', build / name], text=True)
        linked = re.search(r'libbagel.so => (\S+)', libs)
        require(linked and Path(linked[1]).resolve() == (build / 'libbagel.so').resolve()
                and 'not found' not in libs and 'libcuda' not in libs,
                'wrong CPU library')
    return dict(archived_last_src=meta['last_src'], bagel_version=meta['bagel_version'],
                compiler=meta['compiler'], flags=meta['flags'], threads=1,
                python=sys.version.split()[0], numpy=np.__version__, pyscf=pyscf.__version__)


def cation_reference(log, cas):
    # The BAGEL geometry prints sum(Z), before applying the HF and CASSCF charge.
    neutral = re.search(r'Number of electrons\s*:\s*(\d+)', log)
    require(neutral and int(neutral[1]) == 5 and 5 - cas['charge'] == 2 * cas['nclosed'] + cas['nact'],
            'LiH2+ electron count')
    rhf = re.search(r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)', log)
    require(rhf and 0 <= float(rhf[2]) <= 1.e-11 and 'SCF iteration converged.' in log,
            'cation RHF convergence')
    opt = 'Second-order optimization converged.'
    require(opt in log, 'cation CASSCF convergence')
    left, right = log.split(opt)
    dec = r'^\s*(\d+) +([01]) +(\* +)?(-?[0-9.]+) +([0-9.eE+-]+)'
    orbital = [row for row in re.findall(dec, left, re.M) if row[1] == '0'][-1]
    final = re.findall(dec, right, re.M)[-2:]
    require(0 <= float(orbital[-1]) <= 1.e-10 and [r[1] for r in final] == ['0', '1']
            and all(r[2] and 0 <= float(r[-1]) <= 1.e-11 for r in final),
            'cation orbital or CI residual')
    return dict(rhf_Eh=float(rhf[1]), rhf_residual=float(rhf[2]), rhf_iterations=int(rhf[3]),
                orbital_final_index=int(orbital[0]), orbital_residual=float(orbital[-1]),
                ci_residuals=[float(x[-1]) for x in final])


def reference(build, folder, row):
    _, hf, cas, _ = row['job']['bagel']
    folder.mkdir()
    save(folder / 'reference.json', row['job'])
    errors = row['failures'] = {}
    try:
        log, _ = prep.execute(folder, 'reference', build / 'BAGEL', 'reference.json')
        require(hf.get('charge', 0) == cas['charge'], 'charge mismatch')
        check = cation_reference if cas['charge'] else prep.reference_check
        row['reference'] = check(log, cas)
        exp, _ = prep.execute(folder, 'export', build / 'xms_probe', 'ref', 'export')
        row['reference'].update(prep.integrals(folder, exp, cas))
    except (ValueError, RuntimeError, IndexError) as exc:
        errors['reference'] = prep.reason(folder, exc)
        if (folder / 'reference.log').exists():
            log = (folder / 'reference.log').read_text(errors='replace')
            row['diagnostics'] = [line.strip() for line in log.splitlines()
                                  if 'EXCEPTION' in line or 'Convergence not reached' in line]
    else:
        save(folder / 'xms.json', prep.xms_job(SHIFT))
        try:
            log, _ = prep.execute(folder, 'xms', build / 'xms_probe', 'ref', 'xms.json')
            result = prep.parse_smith(log)
            result.pop('seconds')
            require(np.diff(result['energies_Eh'])[0] > 0, 'XMS order')
            row['xms'] = result
        except (ValueError, RuntimeError, IndexError) as exc:
            errors['xms'] = prep.reason(folder, exc)
    save(folder / 'metadata.json', row)
    print(row['key'], errors or 'reference OK', flush=True)


def methods(folder, row):
    if 'reference' in row['failures']:
        return
    with np.load(folder / 'input.npz') as z:
        data = dict(z)
    try:
        solve.compare_ci(data, row)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        row['failures']['fci'] = str(exc)
    for name, order in ORDERS.items():
        try:
            row[name] = solve.run_model(data, order, S)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            row['failures'][name] = str(exc)
    print(row['key'], row['failures'] or row['model_check']['status'], flush=True)


def run(build, out):
    inputs = plan()
    cases = out / 'cases'
    cases.mkdir()
    record = dict(build=archived_build(build), projector_cutoff=prep.PROJECTOR_CUTOFF,
                  third_gap_Eh=prep.THIRD_GAP_EH, random_seed=solve.SEED,
                  smith_inputs=dict(xms=prep.xms_job(SHIFT)),
                  dyall=dict(eta=1.e-6, orders=ORDERS, s=S), points=inputs)
    save(out / 'plan.json', record)
    for row in inputs:
        reference(build, cases / row['key'], row)
    for row in inputs:
        methods(cases / row['key'], row)
    save(out / 'raw.json', record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.build.resolve(strict=True), args.out.resolve(strict=True))
