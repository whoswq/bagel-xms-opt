"""Generate matched small CASSCF cases from geometries included with BAGEL."""
import argparse
import json
from pathlib import Path

# id: (source of coordinates, orbital basis, roots, closed, active)
CASES = {
    'water': ('test/h2o_svp_cas.json', 'cc-pvdz', 3, 1, 8),
    'fulvene': ('examples/xms_opt/01_single_point_efn_det.json', 'cc-pvdz', 3, 18, 6),
    'butadiene': ('test/butadiene_svp_cas_dyson.json', 'cc-pvdz', 4, 11, 8),
    'buttz': ('test/butadiene_svp_cas_dyson.json', 'cc-pvtz', 3, 12, 6),
}


def blocks(source_root, name, table):
    path, basis, roots, closed, active = CASES[name]
    mol = json.loads((source_root / path).read_text())['bagel'][0]
    mol.update(basis=basis, df_basis=basis+'-jkfit')
    hf = dict(title='hf', thresh=1e-10, maxiter=100, diis_size=5, report_scf=True)
    cas = dict(title='casscf', nstate=roots, nact=active, nclosed=closed,
               ci_basis='csf', csf_table=str(table), nspin=0, charge=0, thresh=1e-8,
               maxiter=300, maxiter_fci=100, casscf_opt=dict(enabled=True, profile=True))
    gpu = dict(enabled=True, device=0, profile=True, verify=False, integrals=True,
               df_storage='auto', ozaki2=True, reference_metric=True, pipeline=True,
               ozaki2_exchange_moduli=12, memory_fraction=.95, adaptive_precision=True)
    return {'cpu': [mol, hf, cas], 'gpu': [dict(mol, gpu=gpu), hf, cas]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--source-root', type=Path, default=Path.cwd())
    parser.add_argument('--tables', type=Path, required=True)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for name, (_, _, _, _, n) in CASES.items():
        table = (args.tables / f'cas{n}.bgcsf').absolute()
        if not table.is_file():
            raise FileNotFoundError(table)
        for backend, job in blocks(args.source_root, name, table).items():
            with (args.directory / f'{name}-{backend}.json').open('x') as fh:
                json.dump(dict(bagel=job), fh, indent=2)
                fh.write('\n')
