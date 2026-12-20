"""CI-relaxed orbital Hessian for the SA3 study and its ten-orbital SA2 control."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import scipy.linalg as la

from roots import SA3, record
from full import mixed_density, n, q
from refine import Refined, solve


class Averaged(Refined):
    def __init__(self, common, solver, run, fixed, macro=None):
        cas = json.loads((run / 'input.json').read_text())['bagel'][-1]
        nc, na = cas['nclosed'], cas['nact']
        nr = solver.targets
        if (nc + solver.pairs, na, cas['nstate'], cas['nspin']) != (88, solver.m, nr, 0):
            raise ValueError('Mismatch between TPE input and singlet space')
        no, a = nc + na, slice(nc, nc + na)
        self.space = nc, na, no, a
        src = run / 'snapshots'
        name = 'final' if macro is None else str(macro)
        mo = np.fromfile(src / (name + '.mo')).reshape(n, no, order='F')
        ci = np.fromfile(src / (name + '.ci')).reshape(solver.p.shape[1], nr, order='F')
        log = (run / 'run.log').read_text()
        if macro is None:
            row, = re.findall(r'^CAS_FINAL\s+(.+)$', log, re.M)
            step, rms, *energies = map(float, row.split())
            if not 0 <= rms < 1.0e-8:
                raise ValueError('Unconverged terminal record')
        else:
            row, = re.findall(rf'^ABCD_MACRO iter={macro} (.+)$', log, re.M)
            step = macro
            energies = [float(x) for x in re.findall(r'energy[012]=(\S+)', row)]
            value, = re.findall(rf'^ABCD_GRAD iter={macro} rms=(\S+)', log, re.M)
            rms = float(value)
            if f'ABCD_REJECT iter={macro} ' in log:
                raise ValueError('Rejected iteration')
        if not np.isfinite([rms, *energies]).all() or len(energies) != nr:
            raise ValueError('Unexpected number of states or nonfinite snapshot')
        u = la.cholesky(np.fromfile(common / 'S.bin').reshape(n, n))
        qr = la.qr(u @ mo, mode='full')[0]
        self.c = c = np.column_stack([mo, la.solve_triangular(u, qr[:, no:])])
        self.enuc = np.fromfile(common / 'enuc.bin')[0]
        large = np.memmap(common / 'L.bin', dtype='<f8', shape=(n, n, q), mode='r')
        self.orth = float(abs((u @ c).T @ (u @ c) - np.eye(n)).max())
        if self.orth > 1.0e-10:
            raise ValueError('Extended MO frame is not orthogonal')
        self.l = large.reshape(n, n * q)
        self.h = h = np.fromfile(common / 'H.bin').reshape(n, n)
        self.p, self.r = np.where(
            np.repeat([0, 1, 2], [nc, na, n - no])[:, None]
            > np.repeat([0, 1, 2], [nc, na, n - no])[None, :]
        )
        x = c[:, :no]
        self.lo = lo = (
            (x.T @ self.l).reshape(no, n, q).transpose(1, 0, 2).copy().reshape(n, no * q)
        )
        half = (c.T @ lo).reshape(n, no, q)
        l = half[:no]
        rho = np.einsum('iiP->P', l[:nc, :nc])
        lc = lo.reshape(n, no, q)[:, :nc].copy().reshape(n, -1)
        self.fc = fc = (
            c.T @ (h + 2 * (large.reshape(n * n, q) @ rho).reshape(n, n) - lc @ lc.T) @ c
        )
        ecore = np.trace((c.T @ h @ c + fc)[:nc, :nc]) + self.enuc
        del lc
        aa = l[a, a].copy().reshape(na * na, q)
        v = (aa @ aa.T).reshape(na, na, na, na)
        w, z, ham, res = solver.solve(fc[a, a], v, True)

        self.states = z[:, :nr].copy()
        self.ham = ham
        self.values = w[:5].copy()
        self.inactive = ecore
        self.energy = w[:nr] + ecore
        self.replay, det = record(solver, w, z, ecore, res, ci)
        delta = self.energy - energies
        if max(abs(delta)) > 1.0e-5:
            raise ValueError('Unexpected fixed-orbital replay difference')
        self.replay.update(
            delta=delta.tolist(),
            original=energies,
            rms=rms,
            iteration=int(step),
            orthogonality=self.orth,
            csf_sha256=solver.sha256,
            snapshot_sha256={
                file: hashlib.sha256((src / file).read_bytes()).hexdigest()
                for file in (name + '.mo', name + '.ci')
            },
        )
        if macro is not None:
            self.replay['intermediate'] = True
        print('Five-state replay', self.replay, flush=True)
        np.savez(fixed, mo=mo, det=det, report=json.dumps(self.replay, allow_nan=False))
        self.d, self.g = solver.densities(self.states)
        self.dm = np.eye(no) * 2
        self.dm[a, a] = self.d
        self.G = mixed_density(l, self.d, self.g).reshape(no, no * q)
        f = np.zeros((n, n))
        f[:, :no] = c.T @ (h @ x @ self.dm + lo @ self.G.T)
        self.grad = 2 * (f[self.p, self.r] - f[self.r, self.p])
        self.F = 0.5 * (f + f.T)
        self.half = half
        self.coupling(half, solver, w, z)
        self.preconditioner(half)

        self.replay.update(
            grad_norm=float(la.norm(self.grad)),
            grad_rms=float(la.norm(self.grad) / np.sqrt(len(self.grad))),
            grad_max=float(abs(self.grad).max()),
            occupation=self.occ.tolist(),
        )

    def coupling(self, l, solver, w, z):
        nc, na, no, a = self.space
        # Map rotations to first derivatives of active integrals. The
        # Virtual-closed rotations only affect one-electron terms.
        i, j = solver.i, solver.j
        ac = l[a, :nc].reshape(na * nc, q)
        aa = l[a, a].reshape(na * na, q)
        ua = l[:, a].reshape(n * na, q)
        uc = l[:, :nc].reshape(n * nc, q)
        h = 4 * (uc @ aa.T).reshape(n, nc, na, na)
        k = (ua @ ac.T).reshape(n, na, na, nc).transpose(0, 3, 1, 2)
        h -= k + k.swapaxes(2, 3)
        cl = h[:, :, i, j]
        ux = (ua @ aa.T).reshape(n, na, na, na)
        act = np.empty((n, na, len(solver.ops)))
        for b in range(na):
            dh = np.zeros((n, na, na))
            dh[:, b, :] = self.fc[:, a]
            dh[:, :, b] += self.fc[:, a]
            dv = np.zeros((n, na, na, na, na))
            dv[:, b, :, :, :] = ux
            dv += dv.swapaxes(1, 2).copy()
            dv += dv.transpose(0, 3, 4, 1, 2).copy()
            act[:, b] = solver.coefficients(dh, dv)
        p, r = self.p, self.r
        x = np.where(r < nc)[0]
        y = np.where(r >= nc)[0]
        b = np.where(p < no)[0]
        self.cx = x
        self.cy = np.concatenate((b, y))
        self.cl = cl[p[x], r[x]]
        self.act = np.concatenate((-act[r[b], p[b] - nc], act[p[y], r[y] - nc]))
        self.kernel = solver.kernel(w, z)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('common', type=Path)
    parser.add_argument('table', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('label')
    parser.add_argument('--tol', type=float, default=1.0e-7)
    parser.add_argument('--maxiter', type=int, default=50)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--macro', type=int, help='Analyze an intermediate snapshot, not an endpoint')
    args = parser.parse_args()
    for directory in ('fixed', 'refined', 'checked'):
        Path(directory).mkdir(exist_ok=True)
    cas = json.loads((args.run / 'input.json').read_text())['bagel'][-1]
    if cas['nact'] == 10:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'large'))
        from response import Large
        solver = Large(args.table, cas['nstate'])
    else:
        solver = SA3(args.table)
    obj = Averaged(args.common, solver, args.run, Path('fixed', args.label + '.npz'), args.macro)
    path = Path('refined', args.label + '.json')
    solve(obj, path, args.tol, args.maxiter)
    if args.check:
        from steps import validate

        mode = np.load(path.with_suffix('.npz'))['mode']
        result = validate(obj, solver, mode)
        Path('checked', path.name).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print('Mode validation', result['relaxed'], result['residual'], flush=True)


if __name__ == '__main__':
    main()
