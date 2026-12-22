"""Two-root SU(2) DMRG cost and bond-dimension diagnostic on all archived orbitals.

This pilot measures the evolution of the variational gap. It supplies no error bound.
"""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes


def run(archive, out, threads, dims):
    out.mkdir(parents=True)
    with np.load(archive) as z:
        h, g, constant = z['h'], z['eri'], float(z['enuc'])
        nelec = int(2 * z['nclosed'] + sum(z['nelec']))
    n = len(h)
    if nelec % 2 or h.shape != (n, n) or g.shape != (n,) * 4 or min(dims) < 4:
        raise ValueError('expected a spin-free closed-shell integral archive and positive bond dimensions')
    tic = perf_counter()
    drv = DMRGDriver(
        scratch=str(out / 'scratch'), stack_mem=4 * 2**30, n_threads=threads, symm_type=SymmetryTypes.SU2
    )
    drv.bw.b.Random.rand_seed(61871)
    drv.initialize_system(n_sites=n, n_elec=nelec, spin=0)
    mpo = drv.get_qc_mpo(h1e=h, g2e=g, ecore=constant, iprint=1)
    ket = drv.get_random_mps(tag='PAIR', bond_dim=dims[0], nroots=2)
    t1 = perf_counter()
    bonds = [d for d in dims for _ in range(2)]
    noise = [1.0e-5, 1.0e-5] + [1.0e-6] * (len(bonds) - 4) + [0.0, 0.0]
    drv.dmrg(
        mpo,
        ket,
        n_sweeps=len(bonds),
        tol=0.0,
        bond_dims=bonds,
        noises=noise,
        thrds=[1.0e-7, 1.0e-7] + [1.0e-9] * (len(bonds) - 4) + [1.0e-11] * 2,
        iprint=1,
    )
    t2 = perf_counter()
    b, dw, e = drv.get_dmrg_results()
    if e.shape != (len(bonds), 2) or not np.isfinite(e).all() or (e[:, 1] < e[:, 0]).any():
        raise ValueError('incomplete or invalid spectrum')
    stats = dict(
        block2=version('block2'),
        nelec=nelec,
        norb=n,
        threads=threads,
        seed=61871,
        bond_dims=b,
        noises=noise,
        discarded_weights=dw,
        energies_Eh=e,
        gaps_mEh=(e[:, 1] - e[:, 0]) * 1000,
        setup_s=t1 - tic,
        sweeps_s=t2 - t1,
        peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    with (out / 'pilot.json').open('x') as stream:
        print(json.dumps(stats, default=lambda x: x.tolist(), indent=2, allow_nan=False), file=stream)
    print(stats, flush=True)
    drv.finalize()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--dims', type=int, nargs='+', default=[32, 64, 96, 128])
    a = p.parse_args()
    if len(a.dims) < 2:
        p.error('use two or more bond dimensions')
    run(a.archive, a.work, a.threads, a.dims)
