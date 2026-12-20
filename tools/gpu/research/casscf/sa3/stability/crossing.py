"""C2x-preserving occupied-space interpolation, a control for the 3 -> 4 exchange."""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq, minimize_scalar

from roots import SA3
from symmetry import representation
from overlap import occupations, array, angle
from full import n, nc, no, q, a


def orthogonalize(x, s):
    """Preserve the closed span, then Gram-Schmidt the active orbitals."""
    u = la.cholesky(x.T @ s @ x)
    return la.solve_triangular(u.T, x.T, lower=True).T


def project(c, s, rot, raw):
    signs, frame = [], []
    for m in (c[:, :nc], c[:, a]):
        w, z = la.eigh(m.T @ s @ (rot @ m))
        if min(abs(w)) < 0.99:
            raise ValueError('Endpoint subspace has no reliable parity assignment')
        signs.extend(np.sign(w))
        b = m @ z
        frame.append(b if raw else (b + (rot @ b) * np.sign(w)) * 0.5)
    return np.array(signs), orthogonalize(np.column_stack(frame), s)


def analyze(common, run, solver, raw=False):
    d = run / 'snapshots'
    s = array(common / 'S.bin', (n, n))
    h = array(common / 'H.bin', (n, n))
    geometry = json.loads((run / 'input.json').read_text())['bagel'][0]['geometry']
    rot = representation(geometry, s, h)[0]['C2x']
    u = la.cholesky(s)
    c, b = [array(d / f'{i}.mo', (n, no)) for i in (3, 4)]
    sign, x = project(c, s, rot, raw)
    sign_y, y = project(b, s, rot, raw)
    if not np.array_equal(sign, sign_y):
        raise ValueError('Parity sectors incompatible')
    defect = [
        [angle(u @ v[:, k], u @ w[:, k]) for k in (slice(0, nc), a)] for v, w in ((c, x), (b, y))
    ]
    sigma = []
    for block in (np.arange(nc), np.arange(nc, no)):
        for parity in (-1, 1):
            sub = block[sign[block] == parity]
            m = y[:, sub].T @ s @ x[:, sub]
            sigma.append(float(min(la.svdvals(m))))
            y[:, sub] = y[:, sub] @ la.polar(m)[0]
    if min(sigma) < 0.5:
        raise ValueError('Unreliable orbital alignment')
    union = np.column_stack([x, y])
    metric = union.T @ s @ union
    hcore = union.T @ h @ union
    large = np.memmap(common / 'L.bin', mode='r', dtype='<f8', shape=(n, n * q))
    tmp = (union.T @ large).reshape(2 * no, n, q)
    ell = union.T @ tmp
    del tmp
    parity = [
        np.prod(sign[a][occupations(d / f'{spin}.txt', 8)], axis=1) for spin in ('alpha', 'beta')
    ]
    bits = np.outer(*parity).ravel()
    csf = solver.p.multiply(solver.p) @ bits
    if max(abs(abs(csf) - 1)) > 1.0e-11:
        raise ValueError('CSF basis not parity adapted')
    even, odd = np.where(csf > 0)[0], np.where(csf < 0)[0]
    rows = {}

    def crossing(t):
        if t in rows:
            return rows[t]['odd_minus_even']
        trial = np.vstack([(1 - t) * np.eye(no), t * np.eye(no)])
        trans = orthogonalize(trial, metric)
        frame = union @ trans
        error = float(la.norm(u @ (rot @ frame - frame * sign)))
        if not raw and error > 1.0e-8:
            raise ValueError('C2x frame defect')
        active = trans[:, a]
        closed = trans[:, :nc]
        rho = (closed @ closed.T).ravel() @ ell.reshape((2 * no) ** 2, q)
        temp = (active.T @ ell.reshape(2 * no, -1)).reshape(8, 2 * no, q)
        m = trans.T @ temp
        ac = m[:, :nc].copy().reshape(8, -1)
        aa = m[:, a].copy().reshape(64, -1)
        f = active.T @ hcore @ active + 2 * (aa @ rho).reshape(8, 8) - ac @ ac.T
        v = (aa @ aa.T).reshape(8, 8, 8, 8)
        w, _, ham, res = solver.solve(f, v)
        # Exact C2x projection of the active Hamiltonian suppresses tiny
        # finite-precision parity-forbidden matrix elements. Record both.
        levels = [
            la.eigvalsh(ham[np.ix_(idx, idx)], subset_by_index=[0, 3]) for idx in (even, odd)
        ]
        sorted_levels = np.sort(np.concatenate(levels))
        if levels[0][0] != sorted_levels[0] or sorted_levels[2] != max(levels[0][1], levels[1][0]):
            raise ValueError('Change of target parity sectors')
        gap = float(levels[1][0] - levels[0][1])
        rows[t] = dict(
            t=float(t),
            odd_minus_even=gap,
            gap32=float(np.diff(sorted_levels)[2]),
            raw_gap21=float(w[2] - w[1]),
            raw_gap32=float(w[3] - w[2]),
            max_raw_CI_residual=float(max(res)),
            frame_parity_defect=error,
            offblock_frobenius=float(la.norm(ham[np.ix_(even, odd)])),
        )
        return gap

    t = brentq(crossing, 0.0, 1.0, xtol=1.0e-11)
    if raw:
        # The original endpoint orbitals have a small parity defect. Scan
        # around the sign change, retaining all off-diagonal matrix elements.
        def squared_gap(x):
            crossing(x)
            return rows[x]['raw_gap21'] ** 2

        result = minimize_scalar(
            squared_gap,
            method='bounded',
            bounds=(max(0.0, t - 0.005), min(1.0, t + 0.005)),
            options=dict(xatol=1.0e-11),
        )
        if not result.success:
            raise ValueError('Gap scan failed')
        t = result.x
    crossing(t)
    return dict(
        raw_orbitals=raw,
        root=rows[t],
        projector_sin_change_CA=defect,
        alignment_sigma_min=sigma,
        even_dimension=len(even),
        odd_dimension=len(odd),
        samples=[rows[t] for t in sorted(rows)],
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('common', type=Path)
    ap.add_argument('table', type=Path)
    ap.add_argument('run', type=Path)
    ap.add_argument('--raw', action='store_true')
    args = ap.parse_args()
    print(
        json.dumps(
            analyze(args.common, args.run, SA3(args.table), args.raw), indent=2, allow_nan=False
        )
    )
