"""Lift PT amplitudes for numerical derivatives with all closed shells frozen."""
from math import comb

import numpy as np
from . import response


def lift(problem, space, powers, coefficients, particles):
    """Recover Z C without applying the active Hamiltonian to all external labels.

    Power j of H_active - origin carries the binomial factor for the
    retained orbital shift and the reference energy. Free energies only
    enter the reduced resolvent.
    """
    xp, nf, m = problem.xp, len(problem.vir), problem.m
    d, k, width = len(space), len(powers), nf * m
    nr = 1 if particles == 1 else nf
    if 8 * d * nr * width * 6 > problem.cap:
        raise MemoryError("physical CSF graph exceeds available workspace")
    result = xp.empty((nr, d, width))
    wt = coefficients.reshape(k, width, width)
    e = xp.tile(problem.e, nf)
    if particles == 1:
        tiles = [(None, xp.zeros(1))]
    else:
        tiles = problem._tiles(0, 2, powers[0].shape[1] // m)
    start = 0
    for coef, delta in tiles:
        count = len(delta)
        shift = (problem.origin + delta[:, None] - e[None, :])[:, None, :]
        value = result[start : start + count]
        value.fill(0.0)
        for j, x in enumerate(powers):
            if coef is None:
                block = x[None, :, :]
            else:
                data = x.reshape(d, -1, m).transpose(1, 0, 2).reshape(-1, d * m)
                block = (coef @ data).reshape(count, nf, d, m).transpose(0, 2, 1, 3).reshape(count, d, width)
            for l in range(j, k):
                if l != j:
                    block = block * shift
                value += comb(l, j) * (block.reshape(-1, width) @ wt[l]).reshape(value.shape)
        start += count
    if start != nr:
        raise RuntimeError("missing wavefunction tiles")
    return result.reshape(-1, width)


def normalize(problem, blocks, vectors):
    """Positive inverse square root of the full graph metric before state selection."""
    xp, m = problem.xp, problem.m
    nf = len(problem.vir)
    arrays = [problem.c, blocks[1].reshape(-1, m), blocks[2].reshape(-1, m)]
    gram = sum(x.T @ x for x in arrays)
    lam, u = xp.linalg.eigh(gram)
    if not bool(xp.isfinite(lam).all()) or float(lam.min()) < 1.0 - 1.0e-9:
        raise ValueError("invalid physical wavefunction metric")
    rot = ((u / xp.sqrt(lam)) @ u.T) @ xp.asarray(problem.u.T @ vectors[:, :2])
    if float(xp.linalg.norm(rot.T @ gram @ rot - xp.eye(2))) > 1.0e-10:
        raise ValueError("non-orthogonal normalized states")

    def host(x):
        return xp.asnumpy(x) if xp is not np else x

    zero, one, two = [host(x @ rot) for x in arrays]
    return dict(
        zero=zero, one=one.reshape(-1, nf, 2), two=two.reshape(nf, -1, nf, 2), rotation=problem.rotation
    )


def project(amp, space, particles, xp, max_mib):
    if particles == 1:
        return amp
    return response.physical_pair(amp, space, xp=xp, max_mib=max_mib)
