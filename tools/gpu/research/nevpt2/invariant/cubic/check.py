"""CPU checks of the physical cubic term, finite-s expansion and separated radicals."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyscf
from pyscf import fci
import scipy
from scipy.linalg import block_diag
from scipy.optimize import brentq

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / 'scalar')]
import dyall
import model
import verify
from analytic.pt import Surface
from audit.counterexamples import transform
from cubic import Cubic
from proof import h2
from scalar.validate import coupled, recurrence
from verify import compare, require, state_check


def expansion(e, d, b, v, x, j):
    """Multiply the series of U.T (H0 + lambda V) U through degree three."""
    m = len(e)
    zero = np.zeros((m, m))
    h0 = block_diag(np.diag(e), d)
    interaction = np.block([[zero, b.T], [b, v]])
    s = np.block([[zero, -x.T], [x, np.zeros_like(d)]])
    gauge = block_diag(j, np.zeros_like(d))
    p = np.eye(len(h0), m)
    u = [
        p,
        s @ p,
        s @ (s @ p) / 2 + gauge @ p,
        s @ (s @ (s @ p)) / 6 + (s @ (gauge @ p) + gauge @ (s @ p)) / 2,
    ]
    return [
        sum(u[k].T @ h @ u[n - t - k] for t, h in enumerate((h0, interaction)) for k in range(n - t + 1))
        for n in (2, 3)
    ]


def oracle(data, s):
    """Rebuild both operators on all molecular determinants in the input orbitals."""
    h, g, c = data['h'], data['eri'], data['ci']
    n, p, a = len(h), data['nclosed'], data['nact']
    ne = tuple(p + i for i in data['nelec'])
    nh, nv, cas = verify.embed(n, p, a, ne)

    def matrix(h1, h2):
        return fci.direct_spin1.pspace(h1, h2, n, ne, np=len(nh))[1]

    def fock(dm):
        return h + np.einsum('pqrs,rs->pq', g, dm) - 0.5 * np.einsum('prsq,rs->pq', g, dm)

    full = matrix(h, g)
    e, u = np.linalg.eigh(c.T @ full[np.ix_(cas, cas)] @ c)
    phi = np.zeros((len(nh), len(e)))
    phi[cas] = c @ u
    f = fock(sum(fci.direct_spin1.make_rdm1(y.copy(), n, ne) for y in phi.T) / len(e))
    active = slice(p, p + a)
    hc = fock(np.diag(2.0 * (np.arange(n) < p)))
    hd = block_diag(f[:p, :p], hc[active, active], f[p + a :, p + a :])
    gd = np.zeros_like(g)
    gd[(active,) * 4] = g[(active,) * 4]
    d = matrix(hd, gd)
    d.flat[:: len(d) + 1] += np.mean(np.diag(full - d)[cas])
    out = dict(s=s, determinants=len(nh), cas=compare(d[np.ix_(cas, cas)], full[np.ix_(cas, cas)]))
    q = np.flatnonzero((nh + nv > 0) & (nh <= 2) & (nv <= 2))
    d, b = d[np.ix_(q, q)], full[q] @ phi
    v = full[np.ix_(q, q)] - d
    z, w = np.linalg.eigh(d)
    gap, src = z[:, None] - e, w.T @ b

    def kernel(t):
        return np.divide(-np.expm1(-t * gap**2), gap, out=np.zeros_like(gap), where=gap != 0)

    half = kernel(s / 2)
    x, t = -w @ (half * src), -w @ (kernel(s) * src)
    k2, k3 = (b.T @ t + t.T @ b) / 2, x.T @ v @ x

    # The factor multiplying the divided difference vanishes at equal arguments.
    def diff(y):
        return y[:, :, None] - y[:, None, :]

    dd = np.divide(diff(half), diff(gap), out=np.zeros_like(diff(half)), where=diff(gap) != 0)
    j = -0.5 * np.einsum('ri,rj,rij->ij', src, src, dd * diff(gap * half))
    c2, c3 = expansion(e, d, b, v, x, j)
    y = Cubic(data, order=0, s=s)
    h2mat = u @ (np.diag(e + data['enuc']) + k2) @ u.T
    h3mat = u @ k3 @ u.T
    masks = y.masks[len(c) :]
    ia, ib = [fci.cistring.strs2addr(n, i, col.copy()) for i, col in zip(ne, masks.T)]
    sign = (-1) ** (p * data['nelec'][0])  # move the beta core past the active alpha string

    def mapped(values):
        buf = np.zeros_like(phi)
        buf[q] = values @ u.T @ y._ref.u
        return sign * np.column_stack([fci.addons.transform_ci(col, ne, y.rot)[ia, ib] for col in buf.T])

    out.update(
        external_rows=len(masks),
        generator=compare(y.x, mapped(x)),
        image_Eh=compare(y.image, mapped(v @ x)),
        second_Eh=compare(y.second, h2mat),
        third_Eh=compare(y.third, h3mat),
        total_Eh=compare(y.heff, h2mat + h3mat),
        spectrum=state_check(y.energies, np.linalg.eigvalsh(h2mat + h3mat)),
        bch2_Eh=compare(c2, k2),
        bch3_Eh=compare(c3, k3),
        omitted_gauge_Eh=np.linalg.norm((e[:, None] - e) * j),
        full_parameter_change_Eh=np.linalg.norm(k3 - t.T @ v @ t),
    )
    # Fresh half-s projection, then undo semicanonicalization and apply the same full V.
    ref = Surface(data, order='balanced', eta=1.0e-6, s=s / 2)
    contracted = Cubic(data, s=s)
    require(np.array_equal(ref.masks, y.masks), 'different external ordering')
    buf = np.zeros_like(phi)
    buf[ia * fci.cistring.num_strings(n, ne[1]) + ib] = ref.x[len(c) :]
    old = np.column_stack([fci.addons.transform_ci(col, ne, ref.rot.T).ravel() for col in buf.T])
    xc = sign * old[q] @ ref.u.T @ u
    out['balanced'] = dict(
        generator=compare(contracted.x, mapped(xc)),
        image_Eh=compare(contracted.image, mapped(v @ xc)),
        third_Eh=compare(contracted.third, u @ (xc.T @ v @ xc) @ u.T),
        contraction_change_Eh=np.linalg.norm(contracted.third - h3mat),
    )
    return out


def rotation(m):
    return np.linalg.qr(np.random.default_rng(71).normal(size=(m, m)))[0]


def check_matrices(data, u, left, right=None):
    y = Cubic(verify.rotate(data, u))
    out = dict(cas_residual_Eh=y.residual)
    for name in ('second', 'third', 'heff'):
        h = getattr(left, name)
        if right is not None:
            k = getattr(right, name)
            h = np.kron(h, np.eye(len(k))) + np.kron(np.eye(len(h)), k)
        out[name] = compare(getattr(y, name), u.T @ h @ u)
    out.update(state_check(y.energies, np.linalg.eigvalsh(h)))
    return out


def product(left, right, turn):
    a, b = Cubic(left), Cubic(right)
    return {
        spin: check_matrices(transform(pair) if turn else pair, rotation(4), a, b)
        for spin, pair in zip(('singlet', 'triplet'), coupled(left, right))
    }


def pole():
    zero = brentq(lambda r: h2.pole(h2.rhf(r)[2])[0], 1.2, 1.35, xtol=1.0e-13)
    sing = h2.singlets(4)
    rows = []
    for r in (zero - 0.0001, zero, zero + 0.0001):
        data = h2.rhf(r)[2]
        gap, coupling = h2.pole(data)
        target = np.linalg.eigvalsh(sing.T @ h2.two(data['h'], data['eri']) @ sing)[:3] + data['enuc']
        info = dyall.solve(**data, s=100.0, contraction='full', inspect_resonance=True)['resonance']
        expanded, _ = model.promote_singlets(data, info, {2}, 3)
        row = dict(r_bohr=r, denominator_Eh=gap, coupling_Eh=coupling, fci_Eh=target.tolist())
        for name, d in [('initial', data), ('expanded', expanded)]:
            y = Cubic(d)
            require(np.isfinite(y.heff).all(), 'nonfinite pole scan')
            row[name] = dict(
                second_error_Eh=(np.linalg.eigvalsh(y.second) - target).tolist(),
                cubic_error_Eh=(y.energies - target).tolist(),
                third_Eh=np.linalg.norm(y.third),
            )
        rows.append(row)
        if r == zero:
            require(abs(gap) < 1.0e-10 and coupling > 0.03, 'not a coupled pole')
            require(
                abs(row['initial']['cubic_error_Eh'][2]) > 0.1
                and abs(row['expanded']['cubic_error_Eh'][2]) < 0.01,
                'unexpected third singlet',
            )
            row['oracle'] = oracle(data, 100.0)
    require(rows[0]['denominator_Eh'] * rows[-1]['denominator_Eh'] < 0, 'missing sign change')
    return rows


def run():
    # Two interacting roots give a nonvanishing finite-s model rotation.
    data = verify.fixture(seed=11)
    test = oracle(data, 1.7)
    require(
        min(test['omitted_gauge_Eh'], test['full_parameter_change_Eh']) > 1.0e-9,
        'finite-s negative controls too weak',
    )
    x = Cubic(data)
    left, right = recurrence.radical(0.71), recurrence.radical(1.13)
    return dict(
        settings=dict(order='balanced', eta=1.0e-6, s=100.0, oracle_order=0),
        versions=dict(pyscf=pyscf.__version__, numpy=np.__version__, scipy=scipy.__version__),
        oracle=test,
        model=check_matrices(data, rotation(2), x),
        orbitals=check_matrices(transform(data), np.eye(2), x),
        H3_distinct=product(left, right, False),
        H3_identical_rotated=product(left, left, True),
        H2=pole(),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    report = run()
    with args.out.open('x') as f:
        print(json.dumps(report, indent=2, allow_nan=False), file=f)
