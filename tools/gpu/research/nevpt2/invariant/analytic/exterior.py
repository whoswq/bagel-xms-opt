"""Physical spin-orbital embedding and orbital-connection matrices for Dyall PT2."""
from math import comb

import numpy as np
from scipy.sparse import csr_matrix, eye, kron
from pyscf import fci

from dyall import check, strings


def _single_matrix(f, spin):
    """Representation of the one-body derivative in a fixed ordered spin pair."""
    n = len(f)
    if not spin:
        return csr_matrix((1, 1))
    if len(spin) == 1:
        return csr_matrix(f)
    if spin[0] != spin[1]:
        return kron(f, eye(n), format='csr') + kron(eye(n), f, format='csr')
    # Spatial indices are ascending for equal-spin pairs.
    p, q = np.triu_indices(n, 1)
    addr = np.full((n, n), -1, dtype=int)
    addr[p, q] = np.arange(len(p))
    left, right = [], []
    vals = []
    for i, j, sign in ((p, q, 1.0), (q, p, -1.0)):
        a, b = np.where(j[:, None] != np.arange(n))
        c = j[a]
        left.append(a)
        right.append(addr[np.minimum(b, c), np.maximum(b, c)])
        vals.append(sign * np.sign(c - b) * f[i[a], b])
    return csr_matrix(
        (np.concatenate(vals), (np.concatenate(left), np.concatenate(right))), shape=(len(p), len(p))
    )


def exterior(f, holes, particles, p, o):
    """Derivative of the external offsets, including off-diagonal Fock terms."""
    h = _single_matrix(-f[:p, :p].T, holes)
    v = _single_matrix(f[o:, o:], particles)
    return kron(h, eye(v.shape[0]), format='csr') + kron(eye(h.shape[0]), v, format='csr')


def determinants(n, p, a, occ, target, holes, particles, ih, iv):
    """Convert B coefficients to canonical alpha-then-beta, ascending MO order.

    All model and external amplitudes receive the same (irrelevant) global
    sign. The local operator convention is that of dyall.operators.
    """
    check(n <= 63, 'determinant embedding supports up to 63 spatial MOs')
    nh = len(holes)
    ha = holes.count(0)
    va = particles.count(0)
    hb, vb = nh - ha, len(particles) - va
    # In the temporary order [virtual, active, core], each with alpha before
    # beta, the holes act first. Then undo the spin and orbital permutations.
    parity = (
        ih.sum(axis=1)
        + p * hb
        + nh * sum(occ)
        - nh * (nh - 1) // 2
        + va * (target[0] + p - ha)
        + vb * (sum(target) + 2 * p - nh)
        + target[0] * (p - ha)
        + target[1] * (2 * p - nh)
    )
    sign = 1.0 - 2.0 * (parity % 2)
    masks = []
    for i, count in enumerate(target):
        core = (1 << p) - 1

        def subset(indices, spins):
            return np.sum(1 << indices[:, np.array(spins, dtype=int) == i], axis=1)

        env = core - subset(ih, holes) + subset(iv, particles)
        active = fci.cistring.make_strings(range(a), count).astype(np.int64)
        if i == 0:
            active = np.repeat(active, comb(a, target[1]))
        else:
            active = np.tile(active, comb(a, target[0]))
        masks.append((env[:, None] + (active << p)[None, :]).reshape(-1))
    return np.stack(masks, axis=1), np.repeat(sign, len(strings(a, target)))


def orbital_density(masks, psi, n):
    """Antisymmetric part of <I|a†_p a_q|J>, contracted later with MO gamma.

    Work in the union of external determinants. Annihilator images with
    identical spectators and identical residual spin strings are contracted
    together; no full molecular FCI array is formed.
    """
    m = psi.shape[1]
    rho = np.zeros((m, m, n, n))
    for spin in range(2):
        string, idx = np.unique(masks[:, spin], return_inverse=True)
        other, spectators = np.unique(masks[:, 1 - spin], return_inverse=True)
        _, col = np.nonzero((string[:, None] >> np.arange(n)) & 1)
        if len(col) == 0:
            continue
        col = col.reshape(len(string), -1)
        _, resid = np.unique(string[:, None] - (1 << col), return_inverse=True)
        key = resid.reshape(col.shape)[idx] * len(other) + spectators[:, None]
        _, key = np.unique(key, return_inverse=True)
        rows = col[idx].ravel()
        k = key.ravel()
        shape = n, int(k.max()) + 1
        phases = 1.0 - 2.0 * (np.arange(col.shape[1]) % 2)
        images = []
        for j in range(m):
            v = (psi[:, j, None] * phases).ravel()
            t = csr_matrix((v, (rows, k)), shape=shape)
            for i, s in enumerate(images):
                # Use the transposed orbital entry for the reverse state pair.
                block = (s @ t.T).toarray()
                rho[i, j] += block
                rho[j, i] += block.T
            images.append(t)
    return (rho - rho.swapaxes(2, 3)) * 0.5


def overlap(l, r, mo_overlap, max_pairs=1500000):
    """Independent Slater-minor overlap of two lifted wave functions (small tests)."""

    def string_data(x):
        occ, indices = np.unique(x, return_inverse=True)
        _, j = np.where((occ[:, None] >> np.arange(len(mo_overlap))) & 1)
        return j.reshape(len(occ), -1), indices

    sl = [string_data(x) for x in l.masks.T]
    sr = [string_data(x) for x in r.masks.T]
    check(all(len(a[0]) * len(b[0]) <= max_pairs for a, b in zip(sl, sr)), 'Slater test too large')

    def coefficients(obj, indices):
        return [
            csr_matrix((v, tuple(x[1] for x in indices)), shape=tuple(len(x[0]) for x in indices))
            for v in obj.states.T
        ]

    alpha, beta = (
        np.linalg.det(mo_overlap[x[0][:, None, :, None], y[0][None, :, None, :]]) for x, y in zip(sl, sr)
    )
    left, right = coefficients(l, sl), coefficients(r, sr)
    return np.array([[p.multiply(alpha @ (q @ beta.T)).sum() for q in right] for p in left])
