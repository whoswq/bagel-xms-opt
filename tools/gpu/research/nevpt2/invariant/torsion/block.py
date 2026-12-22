"""Spin-flip symmetric block Davidson seeded with the frozen-core solutions.

The vectors and all sigma builds include both carbon 1s shells. The basis is
packed isometrically only for the Rayleigh-Ritz and orthogonalization steps.
"""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from pyscf import fci, lib
from all_electron import NS, NORB, OCC, require, verify


def pack(x):
    y = lib.pack_tril(np.ascontiguousarray(x))
    y *= np.sqrt(2.0)
    y[DIAG] = np.diag(x)
    return y


def unpack(y):
    a = lib.unpack_tril(np.ascontiguousarray(y))
    a *= np.sqrt(0.5)
    np.fill_diagonal(a, y[DIAG])
    return a


DIAG = (np.arange(NS) + 1) * (np.arange(NS) + 2) // 2 - 1


def unit(a):
    n = np.sqrt(np.einsum('ij,ij->i', a, a))
    require(np.all(n > 1.0e-14), 'dependent trial')
    a /= n[:, None]
    l = np.linalg.cholesky(a @ a.T)
    return np.linalg.inv(l) @ a


def davidson(op, diag, start, nroots, angle, tic, passes, limit=60, tol=4.0e-10):
    nv = len(diag)
    basis, image = (np.empty((limit, nv)) for _ in range(2))
    small = np.zeros((limit, limit))
    trace = []
    n = 0
    add = start
    for iteration in range(1, 101):
        if n + len(add) > limit:
            add = np.vstack((ritz, add))
            n = 0
        add = unit(add)
        for _ in range(passes if n else 0):
            add -= (add @ basis[:n].T) @ basis[:n]
            add = unit(add)
        old, n = n, n + len(add)
        basis[old:n] = add
        for i in range(old, n):
            image[i] = pack(fci.direct_spin0.contract_2e(op, unpack(basis[i]), NORB, OCC))
        small[old:n, :n] = image[old:n] @ basis[:n].T
        small[:old, old:n] = small[old:n, :old].T
        w, u = np.linalg.eigh(small[:n, :n])
        w, u = w[:nroots], u[:, :nroots].T.copy()
        ritz = u @ basis[:n]
        residual = u @ image[:n]
        residual -= w[:, None] * ritz
        norms = np.sqrt(np.einsum('ij,ij->i', residual, residual))
        trace.append(
            dict(
                iteration=iteration,
                space=n,
                actions=len(add),
                energies_Eh=w.tolist(),
                norms=norms.tolist(),
                elapsed_s=perf_counter() - tic,
            )
        )
        print(
            angle,
            iteration,
            n,
            w,
            ' '.join(f'{z:.1e}' for z in norms),
            round(perf_counter() - tic, 2),
            flush=True,
        )
        if max(norms) < tol:
            return w, [unpack(x) for x in ritz], trace
        move = norms >= tol
        add = residual[move]
        for i, e in enumerate(w[move]):
            denom = e - diag
            denom[abs(denom) < 1.0e-4] = -1.0e-4
            add[i] /= denom
    raise ValueError('Davidson did not converge')


def solve(root, val, out, angle, count, keep, passes):
    tic = perf_counter()
    (out / f'{angle:03d}').mkdir(parents=True)
    with np.load(root / f'{angle:03d}/input.npz') as z:
        h, g, en, ci = z['h'], z['eri'], float(z['enuc']), z['ci']
        require(len(h) == 14 and int(z['nclosed']) == 7 and tuple(z['nelec']) == (1, 1), 'wrong reference')
    with np.load(val / f'{angle:03d}.npz') as z:
        addr = z['addr']
        require(np.allclose(z['rotation'], np.eye(14), atol=1.0e-12, rtol=0), 'rotated guess')
        initial = z['ci'][:count]
    require(count >= 2 and len(initial) == count, 'insufficient trial roots')
    trial = []
    for c in initial:
        x = np.zeros((NS, NS))
        x[np.ix_(addr, addr)] = c
        trial.append(pack(x))
    op = fci.direct_spin1.absorb_h1e(h, g, NORB, OCC, 0.5)
    diag = lib.pack_tril(fci.direct_spin1.make_hdiag(h, g, NORB, OCC).reshape(NS, NS))
    energies, vectors, trace = davidson(op, diag, np.array(trial), count, angle, tic, passes)
    for row in trace:
        row['energies_Eh'] = (np.array(row['energies_Eh']) + en).tolist()
    return verify(
        out,
        angle,
        vectors,
        energies + en,
        ci,
        op,
        en,
        [True] * count,
        None,
        trace,
        tic,
        keep,
        f'valence starts, {passes} orthogonalization passes',
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'val', 'out'):
        p.add_argument(arg, type=Path)
    p.add_argument('angles', type=int, nargs='+')
    p.add_argument('--count', type=int, default=4)
    p.add_argument('--passes', type=int, choices=(1, 2), default=2)
    p.add_argument('--keep', action='store_true')
    a = p.parse_args()
    for angle in a.angles:
        solve(a.root, a.val, a.out, angle, a.count, a.keep, a.passes)
