"""A mirror-symmetric slice near Mori and Martinez, JCTC 9, 1155, SI Table S2."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from pyscf import df, fci, gto, lib, scf
from all_electron import NS, NORB, OCC, require
from block import pack, davidson

BOHR = 0.52917721067
OFFSETS_DEG = (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5)


def geometry(theta, twist=0.0):
    """Angles in degrees. The CH2 bisector is measured from the outward C-C direction."""
    a, v, length = 0.7129555991839273, 0.7691090486279202, 0.8466167019425468
    t, p = np.deg2rad([theta, twist])
    x, z = length * np.sin(t), a + length * np.cos(t)
    xyz = np.array(
        [
            [0.0, 0.0, a],
            [0.0, 0.0, -a],
            [x, -v, z],
            [x, v, z],
            [0.8788084035343847, 0.0, -1.3732731809977419],
            [-0.9446133107617302, 0.0, -1.2625876584345872],
        ]
    )
    xyz[2:4, :2] = xyz[2:4, :2] @ np.array([[np.cos(p), np.sin(p)], [-np.sin(p), np.cos(p)]])
    return xyz


def mol_at(xyz, guess=False):
    return gto.M(
        atom=list(zip('CCHHHH', xyz / BOHR)),
        unit='Bohr',
        basis='sto-3g',
        verbose=0,
        spin=2 if guess else 0,
        symmetry='Cs' if guess else False,
    )


def sqrt_metric(s, power):
    w, v = np.linalg.eigh(s)
    return (v * w**power) @ v.T


def guess_basis():
    mol = mol_at(geometry(101), True)
    mf = scf.ROHF(mol).density_fit(auxbasis='cc-pvdz-jkfit').run(conv_tol=1.0e-11, max_cycle=120)
    require(mf.converged, 'triplet start')
    mo = mf.mo_coeff[:, np.argsort(-mf.mo_occ, kind='stable')]
    g = mo.copy()
    g[[3, 8]] *= -1.0
    g[[10, 11]] = g[[11, 10]]
    s = mf.get_ovlp()
    a = mo.T @ s @ g
    sig = np.sign(np.diag(a))
    require(np.linalg.norm(a - np.diag(sig)) < 1.0e-9 and sig[7] * sig[8] < 0, 'Cs orbitals')
    return sqrt_metric(s, 0.5) @ mo, sig


def integrals(basis, xyz):
    mol = mol_at(xyz)
    ao = mol.intor_symmetric('int1e_kin') + mol.intor_symmetric('int1e_nuc')
    mo = sqrt_metric(mol.intor_symmetric('int1e_ovlp'), -0.5) @ basis
    fit = df.DF(mol)
    fit.auxbasis = 'cc-pvdz-jkfit'
    g = fit.ao2mo(mo, compact=False).reshape((NORB,) * 4)
    return mo, mo.T @ ao @ mo, g, mol.energy_nuc()


def strings(sig):
    return np.prod(sig[fci.cistring.gen_occslst(range(NORB), 8)], axis=1)


def pair(x, sg):
    """Resolve the two-state subspace by reflection even at numerically equal energies."""
    y = np.stack([z * sg[:, None] * sg for z in x[:2]])
    b = y.reshape(2, -1) @ np.stack(x[:2]).reshape(2, -1).T
    p, u = np.linalg.eigh((b + b.T) * 0.5)
    require(np.max(abs(p - [-1.0, 1.0])) < 1.0e-9, 'wrong reflection pair')
    return p, u, (u.T @ np.stack(x[:2]).reshape(2, -1)).reshape(2, NS, NS)


def evaluate(folder, theta, last=None, n=2, twist=0.0):
    tic = perf_counter()
    folder.mkdir(parents=True)
    if last is None:
        basis, sig = guess_basis()
        ids = fci.cistring.strs2addr(14, 8, np.array([255, 383]))
        trial = []
        for y in [np.array([[0.0, 1.0], [1.0, 0.0]]) / np.sqrt(2.0), np.diag([1.0, 0]), np.diag([0.0, 1.0])]:
            x = np.zeros((NS, NS))
            x[np.ix_(ids, ids)] = y
            trial.append(pack(x))
        del x
    else:
        with np.load(last / 'orbitals.npz') as z:
            basis, sig = z['basis'], z['sig']
        trial = [pack(np.load(last / f'state{i}.npy')) for i in range(n)]
    xyz = geometry(theta, twist)
    mo, h, g, en = integrals(basis, xyz)
    np.savez(folder / 'orbitals.npz', basis=basis, sig=sig, mo=mo, h=h, eri=g, enuc=en)
    op = fci.direct_spin1.absorb_h1e(h, g, NORB, OCC, 0.5)
    diag = lib.pack_tril(fci.direct_spin1.make_hdiag(h, g, NORB, OCC).reshape(NS, NS))
    w, x, trace = davidson(op, diag, np.asarray(trial), n, theta, tic, 2, limit=60, tol=3.0e-10)
    if twist == 0.0:
        p, u, y = pair(x, strings(sig))
    else:
        p, u, y = np.empty(0), np.eye(2), x[:2]
    energies = np.diag(u.T @ np.diag(w[:2]) @ u) + en
    rows = []
    if n == 3:
        y = list(y) + [x[2]]
        energies = np.append(energies, w[2] + en)
    for i, (e, z) in enumerate(zip(energies, y)):
        chi = fci.direct_spin1.contract_2e(op, z, NORB, OCC)
        res = np.linalg.norm(chi - (e - en) * z)
        ss = fci.spin_op.spin_square0(z, NORB, OCC)[0]
        require(res < 1.0e-9 and abs(ss) < 1.0e-9, 'FCI residual/spin')
        np.save(folder / f'state{i}.npy', z)
        rows.append(dict(energy_Eh=e, residual_Eh=res, spin_squared=ss))
    for r in trace:
        r['energies_Eh'] = (np.asarray(r['energies_Eh']) + en).tolist()
    result = dict(
        theta_deg=theta,
        twist_deg=twist,
        geometry_A=xyz.tolist(),
        roots=rows,
        reflection=p.tolist(),
        even_minus_odd_Eh=energies[1] - energies[0] if not twist else None,
        gap_Eh=abs(energies[1] - energies[0]),
        history=trace,
        wall_s=perf_counter() - tic,
    )
    with (folder / 'result.json').open('x') as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
    print('result', theta, energies, result['even_minus_odd_Eh'], flush=True)
    return result


def snapshot(root):
    row = json.loads((root / 'result.json').read_text())
    # Early checkpoints only recorded the signed gap on the mirror plane.
    if 'twist_deg' not in row and row['even_minus_odd_Eh'] is not None:
        row.update(twist_deg=0.0, gap_Eh=abs(row['even_minus_odd_Eh']))
    return row


def locate(base):
    """Secant on the signed A' - A'' gap. Continue both members of the subspace together."""
    folders = [base / 'p1']
    if not (folders[0] / 'result.json').is_file():
        evaluate(folders[0], 105.25)
    angle = 104.93
    for index in range(2, 8):
        folder = base / f'p{index}'
        if not (folder / 'result.json').is_file():
            evaluate(folder, angle, folders[-1])
        now = snapshot(folder)
        prev = snapshot(folders[-1])
        require(abs(now['theta_deg'] - angle) < 1.0e-7, 'wrong continuation point')
        folders.append(folder)
        gap = now['even_minus_odd_Eh']
        if index == 2:
            require(gap * prev['even_minus_odd_Eh'] < 0, 'no sign change')
        if abs(gap) < 2.0e-10:
            return folders
        angle -= gap * (angle - prev['theta_deg']) / (gap - prev['even_minus_odd_Eh'])
        require(104.93 < angle < 105.25, 'step left bracket')
    raise ValueError('insufficient crossing precision')


def splitting(base, step):
    """Projected first derivatives in a smooth orthonormal frame, including nuclear repulsion."""
    q = snapshot(base)['theta_deg']
    basis = np.load(base / 'orbitals.npz')['basis']
    x = [np.load(base / f'state{i}.npy') for i in (0, 1)]
    partial = []
    for d1, d2 in [(np.rad2deg(step), 0.0), (0.0, np.rad2deg(step))]:
        terms = [integrals(basis, geometry(q + k * d1, k * d2))[1:] for k in (-1, +1)]
        dh, dg, den = [(b - a) / (2 * step) for a, b in zip(*terms)]
        op = fci.direct_spin1.absorb_h1e(dh, dg, NORB, OCC, 0.5)
        d = np.zeros((2, 2))
        for i, xi in enumerate(x):
            sigma = fci.direct_spin1.contract_2e(op, xi, NORB, OCC)
            for j, xj in enumerate(x):
                d[j, i] = np.vdot(xj, sigma) + den * int(i == j)
        require(np.linalg.norm(d - d.T) < 1.0e-9, 'non-Hermitian differential')
        partial.append(d.tolist())
    j = np.array([[d[1][1] - d[0][0], d[0][1] + d[1][0]] for d in partial]).T
    slopes = np.linalg.svd(j, compute_uv=False)
    require(min(slopes) > 1.0e-4, 'rank deficient')
    return dict(
        step_rad=step,
        dH_Eh_per_rad=partial,
        gap_jacobian_Eh_per_rad=j.tolist(),
        slopes_Eh_per_rad=slopes.tolist(),
    )


def write_xyz(xyz, path):
    lines = ['6', 'C2H4 twisted and pyramidalized, angstrom']
    for atom, v in zip('CCHHHH', xyz):
        lines.append(atom + ' ' + ' '.join(f'{x:.16f}' for x in v))
    path.write_text('\n'.join(lines) + '\n')


def certify(base, out):
    folders = locate(base)
    final = folders[-1]
    p = snapshot(final)
    checks = [splitting(final, h) for h in [1.0e-3, 5.0e-4]]
    a, b = [np.array(r['gap_jacobian_Eh_per_rad']) for r in checks]
    require(np.linalg.norm(a - b) < 1.0e-5, 'angular convergence')
    j = (4 * b - a) / 3
    report = dict(
        points=[snapshot(f) for f in folders],
        derivative=checks,
        root=p['theta_deg'],
        gap_jacobian_Eh_per_rad=j.tolist(),
        slopes_Eh_per_rad=np.linalg.svd(j, compute_uv=False).tolist(),
    )
    out.mkdir(exist_ok=True)
    write_xyz(p['geometry_A'], out / 'fci.xyz')
    with (out / 'crossing.json').open('x') as f:
        print(json.dumps(report, indent=2, allow_nan=False), file=f)
    print(p['theta_deg'], p['even_minus_odd_Eh'], j, flush=True)
    return final


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    final = certify(args.work, args.output)
    if not (args.work / 'p0/result.json').exists():
        evaluate(args.work / 'p0', 101.0, n=3)
    if not (args.work / 'third/result.json').exists():
        evaluate(args.work / 'third', snapshot(final)['theta_deg'], args.work / 'p0', n=3)
    with (args.output / 'three_roots.json').open('x') as f:
        print(
            json.dumps([snapshot(args.work / k) for k in ('p0', 'third')], indent=2, allow_nan=False), file=f
        )
