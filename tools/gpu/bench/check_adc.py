"""Small-system RHF singlet ADC(2) check in explicit spin-orbital space.

Use a fixed real orbital spectrum and whitened DF factors from an ADC run.
The dump is headerless little-endian float64: eps[o+v], then B[o+v,o+v,q]
with Q contiguous. No spatial spin summation or doubles elimination from
the production code is used. See the ISR matrix elements in Eq. (9) of
https://kthpanor.github.io/echem/adc-isr/.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import bmat, csr_matrix, diags
from scipy.sparse.linalg import eigsh

from .accuracy import ENERGY, VECTOR, states
from .timings import records


def dimensions(o, v, q):
    """Limit this explicit-matrix check to small orbital spaces."""
    if min(o, v, q) < 1:
        raise ValueError('Expected positive o, v and q')
    n = o + v
    s = o*v
    d = s*s + o*(o-1)*v*(v-1)//2
    # Include spin DF, selected spin ERI blocks, coupling assembly and sparse copies.
    if 8*(6*n*n*q + 128*s*s + 32*s*(o*o+v*v) + 6*s*d + 64*d) > 1500*2**20:
        raise ValueError('Explicit spin check only supports small systems')
    return n, n + n*n*q


def read_dump(path, o, v, q):
    n, count = dimensions(o, v, q)
    if path.stat().st_size != 8*count:
        raise ValueError('DF dump size does not match dimensions')
    data = np.fromfile(path, dtype='<f8', count=count)
    if not np.isfinite(data).all():
        raise ValueError('DF dump contains nonfinite values')
    eps, b = data[:n], data[n:].reshape(n, n, q)
    if not np.allclose(b, b.swapaxes(0, 1), atol=1e-11, rtol=0):
        raise ValueError('DF dump contains asymmetric orbital factors')
    return eps, b


def coulomb(left, right):
    return np.tensordot(left, right, axes=(-1, -1))


def antisym(left, right):
    """<pq||rs> for a common orbital space on the two ket indices."""
    direct = coulomb(left, right).transpose(0, 2, 1, 3)
    return direct - direct.swapaxes(2, 3)


def singles(oo, ov, vv, gap):
    """Form the entire spin SS block before projecting onto singlets."""
    no, nv = gap.shape
    g = antisym(ov, ov)
    t = g / (gap[:, None, :, None] + gap[None, :, None, :])
    corr = -0.25 * np.vdot(g, t)
    vv2 = np.einsum('klac,klbc->ab', t, g, optimize=True)
    oo2 = np.einsum('ikcd,jkcd->ij', t, g, optimize=True)
    cross = np.einsum('ikac,jkbc->iajb', t, g, optimize=True)
    ss = coulomb(ov, ov) - coulomb(oo, vv).transpose(0, 2, 1, 3)
    ss -= 0.5 * (cross + cross.transpose(2, 3, 0, 1))
    ss = ss.reshape(no*nv, no*nv)
    ss += np.diag(gap.ravel())
    ss += 0.25 * np.kron(np.eye(no), vv2 + vv2.T)
    ss += 0.25 * np.kron(oo2 + oo2.T, np.eye(nv))
    # Project each normalized (i_alpha -> a_alpha + i_beta -> a_beta) pair.
    pair = np.arange(no*nv).reshape(no, nv)[::2, ::2].ravel()
    singlet = (ss[pair] + ss[pair + nv + 1]) * 0.5
    return corr, singlet[:, pair] + singlet[:, pair + nv + 1]


def doubles(o, v):
    """Unique i < j, a < b determinants with conserved spin projection."""
    i, j = np.triu_indices(2*o, 1)
    a, b = np.triu_indices(2*v, 1)
    ij, ab = np.where(((i % 2) + (j % 2))[:, None] == ((a % 2) + (b % 2)))
    return i[ij], j[ij], a[ab], b[ab]


def coupling(oo, ov, vv, indices):
    """Assemble <ijab|M|kc> with independent, normalized double determinants."""
    i, j, a, b = indices
    o, v = oo.shape[0]//2, vv.shape[0]//2
    ds = np.zeros((len(i), o*v))
    row = np.arange(len(i))[:, None]
    kbij = antisym(oo, ov.swapaxes(0, 1))
    jc_ab = antisym(ov, vv)
    for p, r, sign in ((a, b, 1), (b, a, -1)):
        k = 2*np.arange(o) + (p % 2)[:, None]
        ds[row, k//2*v + (p//2)[:, None]] += sign * kbij[k, r[:, None], i[:, None], j[:, None]]
    for p, r, sign in ((i, j, 1), (j, i, -1)):
        c = 2*np.arange(v) + (p % 2)[:, None]
        ds[row, (p//2)[:, None]*v + c//2] += sign * jc_ab[r[:, None], c, a[:, None], b[:, None]]
    return ds / np.sqrt(2)


def matrix(eps, b, o):
    v = len(eps) - o
    dimensions(o, v, b.shape[-1])
    spin = np.kron(b, np.eye(2)[:, :, None])
    oo, ov, vv = spin[:2*o, :2*o], spin[:2*o, 2*o:], spin[2*o:, 2*o:]
    gap = np.repeat(eps[o:], 2)[None, :] - np.repeat(eps[:o], 2)[:, None]
    if not np.all(gap > 0):
        raise ValueError('RHF gap must be positive')
    corr, ss = singles(oo, ov, vv, gap)
    idx = doubles(o, v)
    i, j, a, b = idx
    ds = csr_matrix(coupling(oo, ov, vv, idx))
    dd = gap[i, a] + gap[j, b]
    return corr, bmat([[csr_matrix(ss), ds.T], [ds, diags(dd)]], format='csr')


def solve(eps, b, o, nroots):
    ns = o*(len(eps)-o)
    if not 1 <= nroots <= ns:
        raise ValueError('Invalid number of roots')
    corr, adc = matrix(eps, b, o)
    seed = np.random.default_rng(37).normal(size=adc.shape[0])
    omega, x = eigsh(adc, k=nroots, which='SA', v0=seed, tol=1e-12)
    # Pure doubles outside the singlet sector cannot occur below this bound.
    if omega[-1] >= adc.diagonal()[ns:].min():
        raise ValueError('Spin check restricted to roots below the first doubles pole')
    residual = np.linalg.norm(adc @ x - omega*x, axis=0)
    if not np.all(residual < 1e-10):
        raise ArithmeticError('Explicit spin eigenvectors did not converge')
    return corr, omega, (x[:ns]**2).sum(axis=0), residual


def compare(log, corr, omega, weights):
    result, = records(log, 'ADC_RESULT')
    roots = records(log, 'ADC_ROOT')
    if (result['converged'] != 1 or result['nroots'] != len(omega)
            or [r['root'] for r in roots] != list(range(1, len(omega)+1))):
        raise ValueError('Expected a single converged ADC calculation and ordered roots')
    errors = [metric['error'] for _, metric in states(
        [0., *omega], [0.] + [r['omega'] for r in roots])]
    dc = abs(corr - result['correlation'])
    dw = np.max(np.abs(weights - [r['singles'] for r in roots]))
    print(f'ADC_CHECK correlation_error={dc:.6e} max_gap_error={max(errors):.6e} '
          f'max_weight_error={dw:.6e}')
    return dc <= ENERGY and max(errors) <= ENERGY and dw <= VECTOR


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dump', type=Path)
    keys = ('o', 'v', 'q', 'nroots')
    for name in keys:
        parser.add_argument('--' + name, type=int, help='Required only without --log')
    parser.add_argument('--log', type=Path, help='Infer dimensions and compare with one ADC calculation')
    args = parser.parse_args(argv)
    log = args.log.read_text() if args.log else None
    if log is not None:
        dim, = records(log, 'ADC_DIM')
        result, = records(log, 'ADC_RESULT')
        for key in keys:
            value = result[key] if key == 'nroots' else dim[key]
            if getattr(args, key) not in (None, value):
                parser.error(f'--{key} disagrees with the ADC log')
            setattr(args, key, value)
    elif any(getattr(args, key) is None for key in keys):
        parser.error('Supply --log or all of --o, --v, --q and --nroots')
    eps, b = read_dump(args.dump, args.o, args.v, args.q)
    corr, omega, weights, residual = solve(eps, b, args.o, args.nroots)
    print(f'ADC_REF correlation={corr:.16e}')
    for k, w in enumerate(omega):
        print(f'ADC_REF_ROOT root={k+1} omega={w:.16e} singles={weights[k]:.16e} '
              f'residual={residual[k]:.6e}')
    if log is not None and not compare(log, corr, omega, weights):
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
