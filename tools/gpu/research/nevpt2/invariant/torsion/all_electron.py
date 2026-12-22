"""All-electron ethylene FCI using the same fitted integrals as the perturbation methods."""
import argparse
import json
from pathlib import Path
import platform
import resource
from time import perf_counter

import numpy as np
import pyscf
from pyscf import fci, lib

NORB, OCC = 14, (8, 8)
NS = fci.cistring.num_strings(NORB, OCC[0])


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def start_vectors(hdiag, count, seed):
    """Mix low diagonal configurations without enforcing a spatial irrep or a model root."""
    rng = np.random.default_rng(seed)
    indices = np.argpartition(hdiag, 4096)[:4096]
    weights = np.exp(-4 * (hdiag[indices] - np.min(hdiag)))
    for k in range(count):
        x = np.zeros((NS, NS))
        x.ravel()[indices] = weights * rng.standard_normal(len(indices))
        x += x.T.copy()
        yield x / np.linalg.norm(x)


def verify(out, angle, vectors, ens, ci, op, en, flags, seed, trace, tic, keep, method):
    folder = out / f'{angle:03d}'
    solved = perf_counter() - tic
    rows = []
    ids = np.array([fci.cistring.str2addr(NORB, 8, 127 | (1 << i)) for i in (7, 8)])
    for k, (e, x) in enumerate(zip(ens, vectors)):
        y = fci.direct_spin1.contract_2e(op, x, NORB, OCC)
        res = np.linalg.norm(y - (e - en) * x)
        ss = fci.spin_op.spin_square0(x, NORB, OCC)[0]
        if keep:
            np.save(folder / f'root{k}.npy', x)
        rows.append(
            dict(
                energy_Eh=float(e),
                residual_Eh=float(res),
                spin_squared=float(ss),
                converged=bool(flags[k]),
                overlap=(x[np.ix_(ids, ids)].ravel() @ ci).tolist(),
            )
        )
        print(angle, k, rows[-1], flush=True)
    orth = np.linalg.norm(
        [[np.vdot(x, y) - int(i == j) for i, x in enumerate(vectors)] for j, y in enumerate(vectors)]
    )
    result = dict(
        angle_deg=angle,
        spin_determinants=NS**2,
        method=method,
        seed=seed,
        roots=rows,
        history=trace,
        orthogonality=float(orth),
        solver_s=solved,
        wall_s=perf_counter() - tic,
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        threads=lib.num_threads(),
        python=platform.python_version(),
        numpy=np.__version__,
        pyscf=pyscf.__version__,
    )
    with (folder / 'fci.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    tolerance = 1.0e-8 if method == 'broad' else 1.0e-9
    require(
        orth < 1.0e-9
        and all(
            q['residual_Eh'] < tolerance and q['converged'] and abs(q['spin_squared']) < 1.0e-9 for q in rows
        ),
        'residual, spin or orthogonality',
    )
    return result


def run(base, out, angle, count, seed, keep):
    require(count >= 2, 'a multiroot solve is required')
    tic = perf_counter()
    folder = out / f'{angle:03d}'
    folder.mkdir(parents=True)
    with np.load(base / f'{angle:03d}/input.npz') as f:
        h, g, en, ci = f['h'], f['eri'], float(f['enuc']), f['ci']
        require(
            (len(h), int(f['nclosed']), int(f['nact'])) == (NORB, 7, 2) and tuple(f['nelec']) == (1, 1),
            'unexpected model',
        )
    solver = fci.direct_spin0.FCISolver()
    solver.conv_tol_residual = 5.0e-9
    solver.verbose = 0
    diag = solver.make_hdiag(h, g, NORB, OCC)
    trace = []

    def record(env):
        row = dict(
            iteration=env['icyc'] + 1,
            energies_Eh=(env['e'] + en).tolist(),
            norms=env['dx_norm'].tolist(),
            elapsed_s=perf_counter() - tic,
        )
        trace.append(row)
        print(
            angle,
            row['iteration'],
            np.round(row['energies_Eh'], 10),
            ' '.join(f'{z:.1e}' for z in row['norms']),
            round(row['elapsed_s'], 2),
            flush=True,
        )

    ens, vectors = solver.kernel(
        h,
        g,
        NORB,
        OCC,
        ecore=en,
        nroots=count,
        pspace_size=0,
        ci0=list(start_vectors(diag, count, seed)),
        max_cycle=120,
        max_space=48,
        max_memory=16500,
        lindep=1.0e-22,
        tol=1.0e-12,
        callback=record,
    )
    op = fci.direct_spin1.absorb_h1e(h, g, NORB, OCC, 0.5)
    return verify(out, angle, vectors, ens, ci, op, en, solver.converged, seed, trace, tic, keep, 'broad')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('angles', type=int, nargs='+')
    p.add_argument('--count', type=int, default=3)
    p.add_argument('--seed', type=int, default=61479)
    p.add_argument('--keep', action='store_true')
    args = p.parse_args()
    for a in args.angles:
        run(args.base, args.out, a, args.count, args.seed, args.keep)
