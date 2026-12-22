"""Frozen-C 1s diagnostic and starting vectors for ethene torsion all-electron FCI.

Run from invariant/ with OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
and python -B -m torsion.valence WORK --output fresh.json. WORK/refs/DDD/ must
contain input.npz and mo.molden from the same orbital archive. Add --reuse
to reuse existing WORK/val/DDD.npz seeds. The second start always runs.
Exit 1 preserves any failed four-root subspace test, including a cut
through a degenerate pair. The isolated lowest three are checked separately.

Use the proper D2 subgroup at each angle and inversion only at zero degrees.
These are diagnostic postprocessing operations, never irrep restrictions.
Archive names are degrees. ci[k,a,b] uses PySCF's alpha-major string order.
The original input frame is retained after checking the frozen SA projector.
For embedding, set C[np.ix_(z['addr'],z['addr'])] = z['ci'][k] and zero the rest.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyscf
from pyscf import fci, lib

import dyall
from verify import require
from torsion.inputs import read_molden


SEED = 81421


def reduce_input(path):
    data = dict(np.load(path))
    n = len(data['h'])
    require(
        n == 14
        and data['nclosed'] == 7
        and data['nact'] == 2
        and np.array_equal(data['nelec'], [1, 1])
        and data['ci'].shape == (4, 3),
        'unexpected configuration',
    )
    frame = {}
    dyall.prepare(**data, max_dim=16, xp=np, contraction='full', frame=frame)
    orbitals = frame['rotation'][:, :2]
    err = float(np.linalg.norm(orbitals @ orbitals.T - np.diag([1.0, 1.0] + [0.0] * (n - 2))))
    require(err < 1.0e-12, 'frozen subspace is not the first two input MOs')
    # Closed-shell determinant products are invariant under either sign of the
    # determinant of the 2x2 rotation. Avoid rotating the remaining twelve MOs.
    h, g = data['h'], data['eri']
    f = h + 2 * np.einsum('pqii->pq', g[:, :, :2, :2]) - np.einsum('piiq->pq', g[:, :2, :2, :])
    core = float(data['enuc']) + np.trace(h[:2, :2] + f[:2, :2])
    meta = dict(
        frozen_projector_error=err,
        core_energies_Eh=frame['eps'][:2].tolist(),
        first_unfrozen_Eh=float(frame['eps'][2]),
        core_constant_Eh=core,
    )
    return f[2:, 2:], g[2:, 2:, 2:, 2:], core, data['ci'], meta


def solve(work, degree, trial='mixed'):
    t0 = perf_counter()
    name = f'{degree:03d}'
    h, g, core, cas, meta = reduce_input(work / 'refs' / name / 'input.npz')
    norb, nelec = 12, (6, 6)
    strings = fci.cistring.make_strings(range(norb), 6)
    dim = len(strings)
    solver = fci.direct_spin0.FCISolver()
    solver.verbose = 0
    solver.conv_tol_residual = 8.0e-11
    solver.max_memory = 4900
    rng = np.random.default_rng(SEED + degree + (trial != 'mixed'))
    diag = solver.make_hdiag(h, g, norb, nelec).reshape(dim, dim)
    filt = np.exp(-2.0 * (diag - diag.min()))
    seeds = []
    for v in solver.get_init_guess(norb, nelec, 7, diag.ravel()):
        noise = rng.normal(size=(dim, dim))
        noise = (noise + noise.T) * filt
        noise /= np.linalg.norm(noise)
        seeds.append(noise if trial == 'random' else v.reshape(dim, dim) + 0.02 * noise)
    iterations = []

    def record(local):
        iterations.append(int(local['icyc']) + 1)
        if len(iterations) % 10 == 0:
            print(
                name,
                trial,
                'step',
                len(iterations),
                local['e'] + core,
                local['dx_norm'],
                perf_counter() - t0,
                flush=True,
            )

    nroot = 4 if trial == 'mixed' else 5
    e, roots = solver.kernel(
        h,
        g,
        norb,
        nelec,
        ci0=seeds,
        nroots=nroot,
        tol=1.0e-12,
        ecore=core,
        lindep=1.0e-24,
        max_cycle=160,
        max_space=100,
        pspace_size=0,
        callback=record,
    )
    ci = np.array(roots)
    op = fci.direct_spin1.absorb_h1e(h, g, norb, nelec, 0.5)
    resid = [
        float(np.linalg.norm(fci.direct_spin1.contract_2e(op, x, norb, nelec) - (w - core) * x))
        for w, x in zip(e, ci)
    ]
    spin = [float(fci.spin_op.spin_square0(x, norb, nelec)[0]) for x in ci]
    ortho = float(np.linalg.norm(ci.reshape(nroot, -1) @ ci.reshape(nroot, -1).T - np.eye(nroot)))
    ids = fci.cistring.strs2addr(12, 6, np.array([63, 95], dtype=np.int64))
    link = np.array([x[np.ix_(ids, ids)].ravel() @ cas for x in ci])
    ok = bool(
        np.all(solver.converged) and max(resid) < 1.0e-9 and max(map(abs, spin)) < 1.0e-9 and ortho < 1.0e-9
    )
    report = dict(
        angle=degree,
        trial=trial,
        **meta,
        energy_Eh=e.tolist(),
        residual_Eh=resid,
        spin_squared=spin,
        orthogonality=ortho,
        cas_projection=(link**2).tolist(),
        summed_cas_weight=(link**2).sum(axis=1).tolist(),
        three_principal_weights=(np.linalg.svd(link[:3], compute_uv=False) ** 2).tolist(),
        status=np.asarray(solver.converged).tolist(),
        passed=ok,
        callback_steps=len(iterations),
        wall_s=perf_counter() - t0,
    )
    if trial == 'mixed':
        target = work / 'val'
        target.mkdir(exist_ok=True)
        addr = fci.cistring.strs2addr(14, 8, (strings << 2) | 3)
        with (target / (name + '.npz')).open('xb') as out:
            np.savez(out, ci=ci, energies=e, rotation=np.eye(14), addr=addr, report=json.dumps(report))
    print(name, trial, e, report['summed_cas_weight'], resid, spin, ok, perf_counter() - t0, flush=True)
    return report, ci


def symmetry(folder, ci):
    """Apply each C2 to the AO basis, then its sixth exterior power to each spin string."""
    # AO blocks are [1s,2s,px,py,pz] on each C followed by four H 1s functions.
    mo = read_molden(folder)
    with np.load(folder / 'input.npz') as z:
        h, g, cas = z['h'], z['eri'], z['ci']
    signs = [(1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    if folder.name == '000':
        signs.append((-1, -1, -1))
    occ = fci.cistring.gen_occslst(range(12), 6)
    ids = fci.cistring.strs2addr(12, 6, np.array([63, 95], dtype=np.int64))
    fci_chars, cas_chars, diagnostics = [], [], []
    for x, y, z in signs:
        carbons = np.arange(10).reshape(2, 5)[::z].ravel()
        hydrogens = np.arange(10, 14).reshape(2, 2)[::z, ::x].ravel()
        phases = np.r_[[1.0, 1.0, x, y, z] * 2, np.ones(4)]
        op = np.linalg.solve(mo, mo[np.r_[carbons, hydrogens]] * phases[:, None])
        gt = g
        for _ in range(4):
            gt = np.tensordot(gt, op, axes=(0, 0))
        checks = (
            np.linalg.norm(op.T @ op - np.eye(14)),
            np.linalg.norm(op.T @ h @ op - h),
            np.linalg.norm(gt - g),
            np.linalg.norm(op[2:, :2]),
        )
        limits = (np.sqrt(14) * 1.0e-12, np.linalg.norm(h) * 1.0e-12, np.linalg.norm(g) * 1.0e-12, 1.0e-12)
        require(all(a <= b for a, b in zip(checks, limits)), 'symmetry/embedding mismatch')
        diagnostics.append(list(map(float, checks)))
        u = op[2:, 2:]
        wedge = np.empty((len(occ), len(occ)))
        for i in range(0, len(occ), 16):
            a = occ[i : i + 16]
            wedge[i : i + 16] = np.linalg.det(u[a[:, None, :, None], occ[None, :, None, :]])
        # A doubly occupied frozen pair contributes det(core)^2 = 1.
        fci_chars.append([float(np.vdot(c, wedge @ c @ wedge.T)) for c in ci])
        m = wedge[np.ix_(ids, ids)]
        cas_chars.append([float(np.vdot(c, m @ c @ m.T)) for c in cas.T.reshape(-1, 2, 2)])
    labels = {(1, 1, 1): 'A', (-1, -1, 1): 'B1', (-1, 1, -1): 'B2', (1, -1, -1): 'B3'}

    def identify(row):
        if np.max(abs(abs(row) - 1)) > 1.0e-7:
            return 'mixed'
        s = np.sign(row).astype(int)
        return labels[tuple(s[:3])] + (('g' if s[3] > 0 else 'u') if len(s) == 4 else '')

    fci_chars, cas_chars = np.array(fci_chars).T, np.array(cas_chars).T
    pop = np.zeros((len(occ), 12))
    pop[np.arange(len(occ))[:, None], occ] = 1.0
    occupations = np.array([(np.sum(c * c, axis=0) + np.sum(c * c, axis=1)) @ pop for c in ci])
    return dict(
        mean_occupied_active=occupations[:, 5:7].sum(axis=1).tolist(),
        mean_holes_outside_cas=(10 - occupations[:, :5].sum(axis=1)).tolist(),
        mean_particles_outside_cas=occupations[:, 7:].sum(axis=1).tolist(),
        fci_labels=list(map(identify, fci_chars)),
        cas_labels=list(map(identify, cas_chars)),
        fci_characters=fci_chars.tolist(),
        cas_characters=cas_chars.tolist(),
        checks=diagnostics,
    )


def point(work, degree, reuse):
    name = f'{degree:03d}'
    path = work / 'val' / (name + '.npz')
    if reuse and path.exists():
        with np.load(path) as z:
            initial, vec = json.loads(str(z['report'])), z['ci']
        require(initial['angle'] == degree and initial['trial'] == 'mixed', 'incorrect seed archive')
    else:
        initial, vec = solve(work, degree)
    independent, other = solve(work, degree, 'random')
    error = np.subtract(initial['energy_Eh'], independent['energy_Eh'][:4])
    diff = float(np.max(abs(error)))
    gap = float(np.ptp(error))
    overlap = vec.reshape(4, -1) @ other[:4].reshape(4, -1).T
    weights = np.linalg.svd(overlap, compute_uv=False) ** 2
    check = dict(
        max_error_Eh=diff,
        max_gap_error_Eh=gap,
        min_subspace_weight=float(min(weights)),
        corresponding_weights=(overlap.diagonal() ** 2).tolist(),
    )
    check['passed'] = bool(
        initial['passed']
        and independent['passed']
        and max(diff, gap) <= 1.0e-9
        and min(weights) > 1 - 1.0e-8
    )
    chars = symmetry(work / 'refs' / name, other)
    print(name, check, chars['fci_labels'], chars['cas_labels'], flush=True)
    return dict(degrees=degree, mixed=initial, random=independent, spectrum=check, symmetry=chars)


def summarize(record):
    """Count energy checks independently of the root-orientation diagnostics."""
    states, gaps, failed_three = [], [], []
    i, j = np.triu_indices(4, 1)
    for row in record['points']:
        a, b = (np.asarray(row[k]['energy_Eh']) for k in ('mixed', 'random'))
        da = np.abs(a - b[:4])
        dg = np.abs((a[j] - a[i]) - (b[j] - b[i]))
        states.extend(da)
        gaps.extend(dg)
        test = row['spectrum']
        test['gap34_Eh'] = float(b[3] - b[2])
        test['gap45_Eh'] = float(b[4] - b[3])
        test['first_three_passed'] = bool(
            row['mixed']['passed']
            and row['random']['passed']
            and min(np.diff(b[:4])) > 1.0e-8
            and max(max(da[:3]), max(dg[j < 3])) <= 1.0e-9
            and min(test['corresponding_weights'][:3]) > 1 - 1.0e-8
        )
        if not test['first_three_passed']:
            failed_three.append(row['degrees'])
        if test['gap45_Eh'] < 1.0e-8:
            test[
                'warning'
            ] = 'The four-root cut splits a near-degenerate pair. Its fourth vector is not unique in the degenerate limit.'
    record['first_three_failed_angles'] = failed_three
    record['energy_checks'] = {
        label: dict(
            checked=len(errors),
            failed=int(np.count_nonzero(~(np.asarray(errors) <= 1.0e-9))),
            abs_fallback=0,
            maximum_Eh=float(max(errors)),
        )
        for label, errors in [('states', states), ('pairwise_gaps', gaps)]
    }
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--angles', type=int, nargs='+', default=[0, 90, 45, 15, 30, 60, 75])
    parser.add_argument('--reuse', action='store_true', help='reuse the mixed-start vectors in WORK/val')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = [point(args.work, k, args.reuse) for k in args.angles]
    failed = [r['degrees'] for r in results if not r['spectrum']['passed']]
    with args.output.open('x') as out:
        record = dict(
            model='Frozen C 1s FCI, 12 electrons in 12 spatial MOs, 853776 determinants',
            initialization='Four roots from mixed diagonal and filtered random starts, five roots from independent filtered random starts. Compare the lowest four, classify the five.',
            max_state_error_Eh=max(r['spectrum']['max_error_Eh'] for r in results),
            max_gap_error_Eh=max(r['spectrum']['max_gap_error_Eh'] for r in results),
            checks='C2x, C2y, C2z, inversion at 0 deg. Errors are orthogonality, h, eri, frozen leakage.',
            seed=SEED,
            pyscf=pyscf.__version__,
            numpy=np.__version__,
            threads=lib.num_threads(),
            failed_angles=failed,
            points=sorted(results, key=lambda r: r['degrees']),
        )
        print(json.dumps(summarize(record), indent=2, allow_nan=False), file=out)
    if failed or record['first_three_failed_angles']:
        raise SystemExit(1)
