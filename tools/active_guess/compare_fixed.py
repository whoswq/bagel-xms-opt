"""Independent PySCF/NumPy oracle for fixed RHF inputs. No Python in the solver."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.linalg import null_space

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1] / 'examples/active_guess'
CASES = ('water', 'oxirane', 'naphthalene', 'stilbene', 'tpe')


def capture(exe, folder, archive=None):
    """Write a fresh set of fixed RHF matrices without touching previous runs."""
    case = folder.name if archive is None else 'naphthalene'
    spec = json.loads((EXAMPLES / (case + '.json')).read_text())
    cmd = [exe, 'input.json']
    if archive is not None:
        spec['bagel'][0].update(basis='aug-cc-pvtz', df_basis='aug-cc-pvtz-jkfit')
        cmd.append(archive / 'initial.bin')
    folder.mkdir()
    (folder / 'input.json').write_text(json.dumps(spec, indent=2) + '\n')
    with (folder / 'run.log').open('w') as log:
        subprocess.run(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)


def model(spec):
    # PySCF can bind this thread to a single CPU when OMP_PROC_BIND is set.
    # Import after capture so the BAGEL subprocesses inherit the full CPU set.
    from pyscf import gto

    raw = json.loads((HERE.parents[1] / 'src/basis' / (spec['basis'] + '.json')).read_text())
    scale = 0.52917721067 if spec['angstrom'] else 1.0
    atoms = [(a['atom'], np.array(a['xyz']) / scale) for a in spec['geometry']]
    basis = {
        el: [['spdf'.index(s['angular']), *map(list, zip(s['prim'], *s['cont']))] for s in raw[el]]
        for el, _ in atoms
    }
    mol = gto.M(atom=atoms, unit='Bohr', basis=basis, verbose=0)
    mini = gto.M(atom=atoms, unit='Bohr', basis='minao', verbose=0)
    perm = np.arange(mol.nao)
    for k, start in enumerate(mol.ao_loc[:-1]):
        l = mol.bas_angular(k)
        if l >= 2:
            order = {2: [1, 3, 4, 2, 0], 3: [1, 3, 5, 6, 4, 2, 0]}[l]
            perm[start : start + len(order)] = start + np.array(order)
    return mol, mini, perm, gto.intor_cross('int1e_ovlp', mol, mini)


def unit(v):
    return np.asarray(v) / np.linalg.norm(v)


def targets(mini, spec):
    # Independent expressions for the five examples (pure p and sp3).
    indices = {(i + 1, n + xyz): k for k, (i, _, n, xyz) in enumerate(mini.ao_labels(fmt=False))}
    eye = np.eye(mini.nao)

    def ao(i, label):
        return eye[indices[i, label]]

    def p(i, d):
        return sum(x * ao(i, '2p' + axis) for x, axis in zip(unit(d), 'xyz'))

    def endpoint(i, d):
        if mini.atom_charge(i - 1) == 1:
            return ao(i, '1s')
        return (ao(i, '2s') + np.sqrt(3.0) * p(i, d)) / 2.0

    pos = mini.atom_coords()
    columns, roles = [], []
    for t in spec['targets']:
        if t['type'] == 'sigma':
            i, j = t['atoms']
            a = endpoint(i, pos[j - 1] - pos[i - 1])
            b = endpoint(j, pos[i - 1] - pos[j - 1])
            columns.extend([a + b, a - b])
            roles.extend(['occupied', 'virtual'])
        elif t['type'] == 'lone_pair':
            columns.append(p(t['atom'], t['direction']))
            roles.append('occupied')
        elif t['type'] == 'pi':
            ids = t.get('atoms') or [
                i + 1 for i in range(mini.natm) if mini.atom_symbol(i) == t['element']
            ]
            if 'plane' in t:
                a, b, c = pos[np.array(t['plane']) - 1]
                direction = np.cross(b - a, c - a)
            else:
                direction = t['normal']
            columns.extend(p(i, direction) for i in ids)
            roles.extend(['screen'] * len(ids))
        else:
            raise ValueError(t)
    t = np.column_stack(columns)
    gram = t.T @ mini.intor_symmetric('int1e_ovlp') @ t
    return t / np.sqrt(np.diag(gram)), np.array(roles)


def reference(b, metric, fock, roles, role, quota, threshold):
    def frontier(z, k):
        _, vec = np.linalg.eigh(z.T @ fock @ z)
        return z @ (vec[:, -k:] if role == 'occupied' else vec[:, :k])

    q = np.linalg.qr(b[:, roles == role])[0]
    mask = roles == 'screen'
    if mask.any() and q.shape[1] < quota:
        v = b[:, mask]
        v = v - q @ (q.T @ v)
        e, z = np.linalg.eigh(v @ np.linalg.solve(metric[np.ix_(mask, mask)], v.T))
        z = z[:, e > threshold]
        if z.shape[1] > quota - q.shape[1]:
            z = frontier(z, quota - q.shape[1])
        q = np.column_stack([q, z])
    if q.shape[1] < quota:
        q = np.column_stack([q, frontier(null_space(q.T), quota - q.shape[1])])
    return q


def check(folder, archived_mos=None):
    spec, _, guess, _ = json.loads((folder / 'input.json').read_text())['bagel']
    mol, mini, perm, cross = model(spec)
    n, occ = mol.nao, mol.nelectron // 2

    def read(name):
        return np.fromfile(folder / (name + '.bin'), dtype='<f8').reshape(n, -1, order='F')

    c, u, w, f = read('rhf')[perm], read('rotation'), read('orbitals')[perm], read('fock')
    if any(x.shape != (n, n) for x in (c, u, w, f)):
        raise ValueError('Incomplete fixed input')
    checks = {}

    def compare(name, a, b):
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(name)
        err = np.linalg.norm(a - b)
        rel = 1.0e-12 * max(np.linalg.norm(a), np.linalg.norm(b))
        fail = err > max(1.0e-12, rel)
        checks[name] = dict(
            error=float(err),
            limit=float(max(1.0e-12, rel)),
            abs_fallback=int(not fail and err > rel),
            failed=int(fail),
        )

    s = mol.intor_symmetric('int1e_ovlp')
    t, roles = targets(mini, guess)
    b = c.T @ cross @ t
    metric = t.T @ mini.intor_symmetric('int1e_ovlp') @ t
    compare('target_overlaps', read('targets'), b)
    compare('rotation', u.T @ u, np.eye(n))
    compare('mo_coefficients', w, c @ u)
    compare('density', 2 * w[:, :occ] @ w[:, :occ].T, 2 * c[:, :occ] @ c[:, :occ].T)
    # Form C^T S C as (L^T C)^T (L^T C) to avoid catastrophic cancellation
    # in the diffuse virtual block. Compare to the transported *input* metric.
    root = np.linalg.cholesky(s).T
    x0, x1 = root @ c, root @ w
    initial, final = x0.T @ x0, x1.T @ x1
    compare('metric_transport', final, u.T @ initial @ u)
    no = guess['nelec'] // 2
    nv = guess['nact'] - no
    active_space = slice(occ - no, occ + nv)
    compare('active_orthogonality', final[active_space, active_space], np.eye(no + nv))
    archive = None
    if archived_mos is not None:
        if (
            sha256((folder / 'rhf.bin').read_bytes()).hexdigest()
            != '33291bed61f8dc0be64fc36c544d78be0f82aed3c5480328334c40b175c9e3bc'
        ):
            raise ValueError('Wrong archived RHF')
        if (
            sha256(archived_mos.read_bytes()).hexdigest()
            != 'ef306d4d7262aa910594d97cc96ea223d7d2477d430afbe9ef6586c1be5384d7'
        ):
            raise ValueError('Wrong PySCF AVAS archive')
        archive = np.fromfile(archived_mos, dtype='<f8').reshape(n, n, order='F')[perm]
    for role, space, active, k in [
        ('occupied', slice(0, occ), slice(occ - no, occ), no),
        ('virtual', slice(occ, n), slice(occ, occ + nv), nv),
    ]:
        q = reference(b[space], metric, f[space, space], roles, role, k, guess.get('threshold', 0.2))
        ref = np.zeros((n, k))
        ref[space] = q
        actual = u[:, active]
        compare(role + '_projector', actual @ actual.T, ref @ ref.T)
        compare(role + '_cosines', np.linalg.svd(actual.T @ ref, compute_uv=False), np.ones(k))
        if archive is not None:
            # Use the same AO metric for both subspaces. QR removes pre-existing
            # orthogonality errors in the archived ill-conditioned virtuals.
            x, y = [np.linalg.qr(root @ z[:, active])[0] for z in (archive, w)]
            compare('archived_' + role + '_projector', x @ x.T, y @ y.T)
            compare(
                'archived_' + role + '_cosines', np.linalg.svd(x.T @ y, compute_uv=False), np.ones(k)
            )
    return dict(
        failed=sum(x['failed'] for x in checks.values()),
        abs_fallback=sum(x['abs_fallback'] for x in checks.values()),
        input_orthogonality=float(np.linalg.norm(initial - np.eye(n))),
        output_orthogonality=float(np.linalg.norm(final - np.eye(n))),
        checks=checks,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--exe', type=Path, help='Run the compiled fixed-input harness in a new folder')
    parser.add_argument(
        '--archive', type=Path, help='Optional historical naphthalene initial.bin and avas.bin directory'
    )
    args = parser.parse_args()
    if args.archive:
        args.archive = args.archive.resolve(strict=True)
    if args.exe:
        exe = args.exe.resolve(strict=True)
        args.folder.mkdir(parents=True)
        for case in CASES:
            capture(exe, args.folder / case)
        if args.archive:
            capture(exe, args.folder / 'archived', args.archive)
    results = {case: check(args.folder / case) for case in CASES}
    if args.archive:
        results['archived'] = check(args.folder / 'archived', args.archive / 'avas.bin')
    print(json.dumps(results, indent=2, allow_nan=False))
    raise SystemExit(int(any(r['failed'] for r in results.values())))
