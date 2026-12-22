"""Score one specified C2H4 geometry in angstroms, without optimizing its coordinates.

From invariant/ run python -B torsion/compare_ci.py --build BUILD --probe PROBE
--work EMPTY --xyz point.xyz --output result.json [--model 22|43].
For the second model, --other-ref FIRST_WORK also writes the inter-model MO
overlap to EMPTY/cross.bin (first-model rows, current-model columns, Fortran order).
All gaps are energy ordered. Root identity requires a separate wavefunction check.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expansion
import reference as ref
from reference import c, np, require


MODELS = {'22': ref.PRIMARY, '43': ref.Model('bigger', 6, 3, expansion.reconstruct)}


def read_xyz(path):
    lines = path.read_text().splitlines()
    require(len(lines) >= 8 and lines[0].strip() == '6', 'expected a six-atom XYZ with a comment line')
    require(not any(row.strip() for row in lines[8:]), 'expected exactly one XYZ geometry')
    atoms = []
    for label, row in zip('CCHHHH', lines[2:8]):
        fields = row.split()
        require(
            len(fields) == 4 and fields[0].upper() == label, 'expected C C H H H H and x y z in angstroms'
        )
        xyz = [float(x) for x in fields[1:]]
        require(np.isfinite(xyz).all(), 'nonfinite coordinates')
        atoms.append(dict(atom=label, xyz=xyz))
    return atoms


def mo_diagnostics(folder, atoms, data):
    """Check the MO convention and the weight of the two local CH2 plane normals."""
    c.read_log(folder, 'print')
    tests, (mol, s, mo) = ref.verified_basis(folder, atoms, data['h'])
    xyz = mol.atom_coords()
    tests['enuc_error_Eh'] = abs(mol.energy_nuc() - data['enuc'])
    require(tests['enuc_error_Eh'] < 1.0e-10, 'different nuclear repulsion')
    # XYZ specifies atom types, not which two H belong to each carbon. Use the
    # shortest total C-H distance only for the orbital diagnostic, never to reorder atoms.
    hydrogen = range(2, 6)
    distance = np.linalg.norm(xyz[:2, None, :] - xyz[None, :, :], axis=2)
    first = min(
        combinations(hydrogen, 2), key=lambda pair: sum(distance[int(i not in pair), i] for i in hydrogen)
    )
    pairs = [first, tuple(i for i in hydrogen if i not in first)]
    tests['ch2_h_indices_0based'] = pairs
    local = np.zeros((14, 2))
    for i, (j, k) in enumerate(pairs):
        axis = np.cross(xyz[j] - xyz[i], xyz[k] - xyz[i])
        if np.linalg.norm(axis) < 1.0e-10:
            tests['pi_principal_weights'] = None
            return tests
        ids = [mol.search_ao_label('C 2p' + d)[i] for d in 'xyz']
        local[ids, i] = axis / np.linalg.norm(axis)
    p, a = data['nclosed'], data['nact']
    gram = np.linalg.cholesky(local.T @ s @ local)
    link = np.linalg.solve(gram, local.T @ s @ mo[:, p : p + a])
    tests['pi_principal_weights'] = np.linalg.svd(link, compute_uv=False) ** 2
    return tests


def score(build, probe, work, atoms, model='22', other_ref=None):
    spec = MODELS[model]
    setup = ref.job(0, spec)
    molecule, _, cas_job, _ = setup['bagel']
    molecule['geometry'] = atoms
    if other_ref is not None:
        other = json.loads((other_ref / 'reference.json').read_text())['bagel'][0]
        require(other == molecule, 'other reference uses a different geometry or basis')
    work.mkdir(parents=True, exist_ok=True)
    require(not any(work.iterdir()), 'use an empty work directory')
    data, cas, tests, diag = ref.prepare_archive(build, probe, work, setup, spec)
    tests.pop('transform_s', None)
    ref.extra_jobs(build, probe, work, setup, smaller=other_ref)
    tests.update(mo_diagnostics(work, atoms, data))
    if other_ref is not None:
        _, tests['cross_basis'] = expansion.compare_basis(other_ref, work, data)
    tests['sa_fock_gaps_Eh'] = ref.fock_gaps(data)
    energies = dict(casscf=cas, xms=ref.xms_check(work, tests, diag))
    dyall, _ = ref.dyall_check(data, cas, tests, diag, None)
    energies.update(dyall)
    for label, e in energies.items():
        require(len(e) == 3 and np.isfinite(e).all() and min(np.diff(e)) >= 0, f'invalid {label} spectrum')
    return dict(
        model=model,
        geometry_A=atoms,
        basis=molecule['basis'],
        df_basis=molecule['df_basis'],
        casscf=cas_job,
        smith=c.smith()['smith'],
        diagnostics=diag,
        tests=tests,
        energies_Eh=energies,
        gaps_Eh={label: e[1] - e[0] for label, e in energies.items()},
        gaps_12_Eh={label: e[2] - e[1] for label, e in energies.items()},
        numpy=np.__version__,
        pyscf=c.pyscf.__version__,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'probe', 'work', 'xyz', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--model', choices=MODELS, default='22')
    parser.add_argument('--other-ref', type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), 'choose a new output file')
    report = score(
        args.build.resolve(strict=True),
        args.probe.resolve(strict=True),
        args.work.resolve(),
        read_xyz(args.xyz),
        args.model,
        args.other_ref.resolve(strict=True) if args.other_ref else None,
    )
    with args.output.open('x') as stream:
        json.dump(report, stream, default=lambda x: x.tolist(), indent=2, allow_nan=False)
        stream.write('\n')
    print('S1-S0 gaps (Eh)', report['gaps_Eh'])
