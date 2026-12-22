"""Equal-weight singlet SA3 π/π* archive for the rigid C2H4 torsion cut."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Callable, NamedTuple

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / 'xms/intersections')]
import compare as c
from compare import np, require
from cubic import Cubic
from torsion.inputs import verified_basis

os.environ['BAGEL_SHARE'] = str(c.ROOT / 'src/basis')
ANGLES = (0, 90, 45, 15, 30, 60, 75)


class Model(NamedTuple):
    directory: str
    nclosed: int
    nact: int
    reconstruct: Callable


PRIMARY = Model('refs', 7, 2, c.reconstruct)


def geometry(angle):
    phi = math.radians(angle / 2)
    ch, beta, half = 1.086, math.radians(121.7), 0.669
    axial, radial = half - ch * math.cos(beta), ch * math.sin(beta)
    coords = [[0.0, 0.0, half], [0.0, 0.0, -half]]
    for side in (1, -1):
        for sign in (1, -1):
            coords.append([sign * radial * math.cos(phi), side * sign * radial * math.sin(phi), side * axial])
    return [dict(atom=label, xyz=xyz) for label, xyz in zip('CCHHHH', coords)]


def job(angle, model=PRIMARY):
    ref = c.reference('lih')
    mol, _, cas, _ = ref['bagel']
    mol.update(basis='sto-3g', df_basis='cc-pvdz-jkfit', geometry=geometry(angle))
    p, a = model.nclosed, model.nact
    cas.update(nclosed=p, nact=a, nstate=3, active=list(range(p + 1, p + a + 1)))
    return ref


def prepare_archive(build, probe, folder, ref, model=PRIMARY):
    """Run SA3 and save the exact MO inputs shared by XMS, Dyall and the FCI checks."""
    c.save(folder / 'reference.json', ref)
    c.save(folder / 'smith.json', c.smith())
    text = c.execute(folder, 'reference', build / 'BAGEL', 'reference.json')
    diag = c.convergence(text, 3)
    c.execute(folder, 'export', probe, 'ref', 'export')
    data, cas, tests = model.reconstruct(folder, ref['bagel'][2])
    with (folder / 'input.npz').open('xb') as fout:
        np.savez(fout, **data)
    return data, cas, tests, diag


def generate(angle, build, probe, folder, model):
    folder.mkdir()
    _, cas, tests, diag = prepare_archive(build, probe, folder, job(angle, model), model)
    print(angle, cas, diag, tests, flush=True)


def extra_jobs(build, probe, folder, ref, adjacent=None, smaller=None):
    c.save(
        folder / 'print.json',
        dict(
            bagel=[dict(title='load_ref', file='ref'), dict(title='print', orbitals=True, file='mo.molden')]
        ),
    )
    c.execute(folder, 'print', build / 'BAGEL', 'print.json')
    c.execute(folder, 'xms', probe, 'ref', 'smith.json')
    c.save(folder / 'integrated.json', dict(bagel=ref['bagel'][:3] + [c.smith()['smith']]))
    c.execute(folder, 'integrated', build / 'BAGEL', 'integrated.json')
    if smaller:
        c.execute(folder, 'overlap', build / 'overlap', smaller / 'ref', 'ref')
    if adjacent:
        target = folder / 'adjacent' if smaller else folder
        if smaller:
            target.mkdir()
        c.execute(target, 'overlap', build / 'overlap', adjacent / 'ref', folder / 'ref')


def orbital_check(angle, folder, data):
    """Use Molden only to identify the active space. All energies use archive integrals."""
    c.read_log(folder, 'print')
    tests, (mol, s, coeff) = verified_basis(folder, geometry(angle), data['h'])
    phi = math.radians(angle / 2)
    local = np.zeros((14, 2))
    local[mol.search_ao_label('C 2px'), [0, 1]] = [-math.sin(phi), math.sin(phi)]
    local[mol.search_ao_label('C 2py'), [0, 1]] = math.cos(phi)
    p = data['nclosed']
    overlap = local.T @ s @ coeff[:, p : p + data['nact']]
    sv = np.linalg.svd(np.linalg.solve(np.linalg.cholesky(local.T @ s @ local), overlap), compute_uv=False)
    tests['pi_principal_weights'] = sv**2
    return tests, (mol, s, coeff)


def symmetry_check(basis, data):
    """Assess the same fixed nuclear geometry under C2 operations in the STO-3G AO basis."""
    mol, s, coeff = basis
    xyz = mol.atom_coords()
    ranges = mol.aoslice_by_atom()[:, 2:]
    rotations = {}
    checks = []
    for k, axis in enumerate('xyz'):
        signs = np.eye(3, dtype=int)[k] * 2 - 1
        distance = np.linalg.norm(xyz[:, None, :] * signs - xyz[None, :, :], axis=-1)
        perm = np.argmin(distance, axis=1)
        require(np.max(np.min(distance, axis=1)) < 1.0e-10, 'C2 does not permute nuclei')
        rows = [i for b in perm for i in range(*ranges[b])]
        ao_sign = np.array([1, 1, *signs] * 2 + [1] * 4)
        u = coeff.T @ s @ (ao_sign[:, None] * coeff[rows])
        rotations['C2' + axis] = u
        eri = np.einsum('ijkl,ia,jb,kc,ld->abcd', data['eri'], u, u, u, u, optimize=True)
        checks.append(
            [
                np.linalg.norm(u.T @ u - np.eye(14)),
                np.linalg.norm(u.T @ data['h'] @ u - data['h']),
                np.linalg.norm(eri - data['eri']),
            ]
        )
    err = np.max(checks, axis=0)
    require(max(err) < 1.0e-10, 'C2 integral symmetry')
    return rotations, dict(orthogonality=err[0], h_Eh=err[1], eri_Eh=err[2])


def overlap(s, left, data):
    """Overlap of spin products with all closed orbitals included in both determinants."""
    p, a = data['nclosed'], data['nact']
    active = slice(p, p + a)
    occ = c.fci.cistring.gen_occslst(range(p, p + a), data['nelec'][0])
    ids = np.array([list(range(p)) + list(v) for v in occ])
    minors = np.linalg.det(s[ids[:, None, :, None], ids[None, :, None, :]])
    t = data['ci'].T.reshape(3, len(occ), len(occ))
    m = left.T @ (minors @ t @ minors.T).reshape(3, -1).T
    weights = np.linalg.svd(m, compute_uv=False)
    require(max(weights) <= 1.0 + 1.0e-9, 'invalid determinant overlaps')
    return dict(
        active_singular_values=np.linalg.svd(s[active, active], compute_uv=False),
        absolute_cas_overlap=np.abs(m),
        cas_singular_values=weights,
    )


def link(folder, left, data, rotations):
    c.read_log(folder, 'overlap')
    s = np.fromfile(folder / 'cross.bin').reshape(14, 14, order='F')
    result = overlap(s, left, data)
    if rotations:
        # Keep the raw link. Select a relative symmetry operation for this edge only.
        # On this open path the products of the selected operations fix the branch.
        operations = {'E': result}
        operations.update({label: overlap(s @ u, left, data) for label, u in rotations.items()})
        scores = {k: float(min(o['active_singular_values'])) for k, o in operations.items()}
        best = next(k for k, v in scores.items() if v >= max(scores.values()) - 1.0e-8)
        row = operations[best].copy()
        result.update(active_min_by_operation=scores, relative_operation=best, aligned=row)
    return result


def fock_gaps(data):
    """Diagonalize the state-averaged one-electron Fock operator in the three-state CAS basis."""
    p, a, occ, ci = (data[k] for k in ('nclosed', 'nact', 'nelec', 'ci'))
    sl = slice(p, p + a)
    d = np.zeros_like(data['h'])
    d[:p, :p] = np.eye(p) * 2
    d[sl, sl] = sum(c.fci.direct_spin1.make_rdm1(v, a, occ) for v in ci.T) / 3.0
    eri = data['eri']
    f = data['h'] + np.einsum('pqrs,rs->pq', eri, d) - 0.5 * np.einsum('prsq,rs->pq', eri, d)
    image = [c.fci.direct_spin1.contract_1e(f[sl, sl], v, a, occ).ravel() for v in ci.T]
    return np.diff(np.linalg.eigvalsh(ci.T @ np.column_stack(image)))


def xms_check(folder, tests, diag):
    log = c.read_log(folder, 'xms')
    energies, diag['xms'] = c.xms(log, 3)
    _, ground, count = c.field(log, 'XMS_TIME')
    require(abs(float(ground) - energies[0]) < 1.0e-10 and int(count) == 3, 'XMS probe disagreement')
    direct = c.read_log(folder, 'integrated')
    c.convergence(direct, 3)
    values, diag['integrated_xms'] = c.xms(direct, 3)
    err = c.error(energies, values)
    tests.update(
        integrated_xms_Eh=values,
        integrated_vs_archive_xms_error_Eh=err,
        integrated_vs_archive_pass=err <= 1.0e-9,
    )
    if err > 1.0e-9:
        print('FAILED direct vs archive XMS', folder.name, err, flush=True)
        for label, text in [('archive', log), ('integrated', direct)]:
            block = text.split('++ Extended multi-state CASPT2 (XMS-CASPT2) rotation matrix ++')[1]
            tests[label + '_initial_rotation'] = np.array(
                [[float(x) for x in line.split()[1:]] for line in block.strip().splitlines()[1:4]]
            )
    return energies


def dyall_check(data, cas, tests, diag, plan):
    """Check the quadratic part via the independent solver for each contraction."""
    energies = {}
    for name, order, solver, params in [
        ('balanced', 'balanced', c.accelerated.solve, dict(order='balanced', eta=1.0e-6)),
        ('full', 0, c.dyall.solve, dict(contraction='full')),
    ]:
        model = Cubic(data, order=order, plan=plan)
        plan = model.plan
        second = np.linalg.eigvalsh(model.second)
        check = solver(**data, device='cpu', s=100.0, **params)
        require(np.linalg.norm(check['h0'] - np.diag(cas)) <= 1.0e-9, 'wrong PT reference')
        error = c.error(check['energies'], second)
        require(error <= 1.0e-9, 'second-order energy or gap disagreement')
        tests[name + '_pt2_error_Eh'] = error
        fallback = {k: v['fallback'] for k, v in check.get('profile', {}).items() if 'fallback' in v}
        diag[name] = dict(
            cas_residual_Eh=model.residual,
            damped_fraction=check['damped_fraction'],
            pt2_check_fallback=fallback,
        )
        energies[name] = second
        energies['cubic' if order else 'full_cubic'] = model.energies
    return energies, plan


def analyze(refs, model, compare_basis):
    plan = previous = None
    points = []
    for angle in sorted(ANGLES):
        folder = refs / f'{angle:03d}'
        ref = job(angle, model)
        require(
            json.loads((folder / 'reference.json').read_text()) == ref
            and json.loads((folder / 'smith.json').read_text()) == c.smith(),
            'inputs changed',
        )
        diag = c.convergence(c.read_log(folder, 'reference'), 3)
        data, cas, tests = model.reconstruct(folder, ref['bagel'][2])
        tests.pop('transform_s', None)
        with np.load(folder / 'input.npz') as saved:
            require(all(np.array_equal(saved[k], v) for k, v in data.items()), 'different FCI input')
        orbital, basis = orbital_check(angle, folder, data)
        tests.update(orbital)
        require(min(tests['pi_principal_weights']) > 0.5, 'lost pi pair')
        rotations = {}
        if compare_basis:
            _, tests['cross_basis'] = compare_basis(refs.parent / 'refs' / folder.name, folder, data)
            rotations, tests['symmetry_errors'] = symmetry_check(basis, data)
        if previous is not None:
            location = folder / 'adjacent' if compare_basis else folder
            tests['previous'] = link(location, previous, data, rotations)
        previous = data['ci']
        tests['sa_fock_gaps_Eh'] = fock_gaps(data)
        energies = dict(casscf=cas, xms=xms_check(folder, tests, diag))
        pt, plan = dyall_check(data, cas, tests, diag, plan)
        energies.update(pt)
        require(all(np.isfinite(e).all() and min(np.diff(e)) > 0 for e in energies.values()), 'invalid roots')
        points.append(dict(angle_deg=angle, energies_Eh=energies, diagnostics=diag, tests=tests))
        print(
            angle, 'S1-S0 mEh', {k: round(1.0e3 * (v[1] - v[0]), 6) for k, v in energies.items()}, flush=True
        )
    return dict(
        casscf=job(0, model)['bagel'][2],
        smith=c.smith()['smith'],
        numpy=np.__version__,
        pyscf=c.pyscf.__version__,
        points=points,
    )


def run(models=(PRIMARY,), compare_basis=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path)
    parser.add_argument('--probe', type=Path)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--analyze-only', action='store_true')
    args = parser.parse_args()
    work = args.work.resolve()
    reports = []
    for model in models:
        refs = work / model.directory
        if not args.analyze_only:
            if not args.build or not args.probe:
                parser.error('supply --build and --probe for a fresh run')
            build, probe = args.build.resolve(strict=True), args.probe.resolve(strict=True)
            refs.mkdir()
            for angle in ANGLES:
                generate(angle, build, probe, refs / f'{angle:03d}', model)
            for angle in ANGLES:
                previous = refs / f'{angle-15:03d}' if angle else None
                smaller = work / 'refs' / f'{angle:03d}' if compare_basis else None
                extra_jobs(build, probe, refs / f'{angle:03d}', job(angle, model), previous, smaller)
        reports.append(analyze(refs, model, compare_basis))
    report = reports[0]
    if len(reports) == 2:
        report['trial44'] = reports[1]
    with args.output.open('x') as stream:
        json.dump(report, stream, default=lambda x: x.tolist(), allow_nan=False, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    run()
