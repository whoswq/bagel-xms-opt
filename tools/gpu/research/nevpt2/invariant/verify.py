"""Independent determinant oracle and condition tests for the Dyall solver."""
import argparse
import json
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
from pyscf import fci

import dyall


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


def compare(actual, expected):
    diff = np.linalg.norm(actual-expected)
    scale = max(np.linalg.norm(actual), np.linalg.norm(expected))
    require(np.isfinite(diff) and diff <= 1.e-12*max(scale, 1.), (diff, scale))
    return dict(error=float(diff), scale=float(scale), abs_fallback=int(diff > scale*1.e-12), failed=0)


def gaps(e):
    return np.subtract.outer(e, e)[np.triu_indices(len(e), 1)]


def state_check(left, right):
    result = {}
    for label, values in [('states', (left, right)), ('gaps', (gaps(left), gaps(right)))]:
        err = np.abs(values[0] - values[1])
        require(np.all(err <= 1.e-9), f'bad {label}: {err}')
        result[label] = dict(checked=len(err), failed=0, abs_fallback=0,
                             max_abs_Eh=float(err.max(initial=0.)))
    return result


def embed(n, p, a, ne):
    # Occupation masks in PySCF's alpha-major determinant layout.
    core, ext = (1 << p)-1, (1 << n)-(1 << (p+a))
    def mask(which, hole):
        counts = []
        for count in ne:
            counts.append([int((i & which)).bit_count()
                           for i in fci.cistring.make_strings(range(n), count)])
        s = np.add.outer(*counts).ravel()
        return 2*p-s if hole else s
    nh, nv = mask(core, True), mask(ext, False)
    return nh, nv, np.flatnonzero((nh == 0) & (nv == 0))


def oracle(inp, s):
    """Full molecular determinant matrices, no spin-string factorization or semicanonicalization."""
    h, g, c = inp['h'], inp['eri'], inp['ci']
    n, p, a = len(h), inp['nclosed'], inp['nact']
    ne = tuple(p+i for i in inp['nelec'])
    nh, nv, cas = embed(n, p, a, ne)
    def matrix(h1, h2):
        return fci.direct_spin1.pspace(h1, h2, n, ne, np=len(nh))[1]
    full = matrix(h, g)
    energies, rotation = np.linalg.eigh(c.conj().T @ full[np.ix_(cas, cas)] @ c)
    vec = np.zeros((len(nh), len(energies)), dtype=c.dtype)
    vec[cas] = c @ rotation
    dm = np.zeros_like(h)
    for v in vec.T:
        for part in [v.real, v.imag]:
            dm += fci.direct_spin1.make_rdm1(part.copy(), n, ne)/len(energies)
    def jk(d):
        return np.einsum('abij,ij->ab', g, d) - .5*np.einsum('aijb,ij->ab', g, d)
    f = h + jk(dm)
    hd, gd = np.zeros_like(h), np.zeros_like(g)
    act = slice(p, p+a)
    for sl in [slice(p), slice(p+a, n)]:
        hd[sl, sl] = f[sl, sl]
    dc = np.zeros_like(h)
    dc[:p, :p] = np.eye(p)*2
    hd[act, act] = (h + jk(dc))[act, act]
    gd[act, act, act, act] = g[act, act, act, act]
    d = matrix(hd, gd)
    shift = np.mean(np.diag(full)[cas] - np.diag(d)[cas])
    require(np.linalg.norm((full-d)[np.ix_(cas, cas)] - shift*np.eye(len(cas))) < 1e-11,
            'Dyall and CAS blocks disagree')
    blocks = {}
    for i, j in product(range(3), repeat=2):
        q = np.flatnonzero((nh == i) & (nv == j))
        if i+j == 0 or not q.size:
            continue
        vals, states = np.linalg.eigh(d[np.ix_(q, q)])
        b = states.T @ full[np.ix_(q, cas)] @ vec[cas]
        gap = vals[:, None]+shift-energies
        y = np.divide(1.-np.exp(-s*gap**2), gap, out=np.zeros_like(gap), where=gap != 0)
        x = -b.conj().T @ (b*y)
        blocks[f'{i}h{j}p'] = rotation @ ((x+x.conj().T)/2) @ rotation.conj().T
    h0 = rotation @ np.diag(energies+inp['enuc']) @ rotation.conj().T
    return h0, blocks


def fixture(seed=13, p=2, a=3, nv=2, occ=(2, 1), roots=2, df=False):
    n = p+a+nv
    rng = np.random.default_rng(seed)
    l = rng.normal(size=(n+4, n, n))*.044
    l += l.transpose(0, 2, 1)
    g = np.einsum('Lpq,Lrs->pqrs', l, l)
    h = rng.normal(size=(n, n))*.032
    h += h.T
    h += np.diag([-2.]*p + [-.5]*a + [.7]*nv)
    ne = tuple(i+p for i in occ)
    _, _, cas = embed(n, p, a, ne)
    # Independent CAS block from the full molecular Hamiltonian.
    full = fci.direct_spin1.pspace(h, g, n, ne, np=comb(n, ne[0])*comb(n, ne[1]))[1]
    _, v = np.linalg.eigh(full[np.ix_(cas, cas)])
    return dict(h=h, eri=l if df else g, ci=v[:, :roots], nclosed=p, nact=a, nelec=occ, enuc=1.5)


def fragments(left, right):
    """Union of disjoint integrals, explicitly antisymmetrized product of model columns."""
    inputs = [left, right]
    p, a = (sum(k[t] for k in inputs) for t in ('nclosed', 'nact'))
    n = sum(len(k['h']) for k in inputs)
    h, g = np.zeros((n, n)), np.zeros((n,)*4)
    occ = tuple(np.add(left['nelec'], right['nelec']))
    c = np.zeros((dyall.dimension(a, occ), left['ci'].shape[1]*right['ci'].shape[1]))
    masks = []
    ic, ia, iv = 0, p, p+a
    for k in inputs:
        nc, na = k['nclosed'], k['nact']
        nv = len(k['h'])-nc-na
        ids = np.r_[ic:ic+nc, ia:ia+na, iv:iv+nv]
        h[np.ix_(ids, ids)] = k['h']
        g[np.ix_(ids, ids, ids, ids)] = k['eri']
        masks.append([(i << (ia-p), j << (ia-p)) for i, j in product(
            *[fci.cistring.make_strings(range(na), e) for e in k['nelec']])])
        ic, ia, iv = ic+nc, ia+na, iv+nv
    # With fixed spin counts the reordering parity is common to every determinant.
    addr = {(alpha, beta): i for i, (alpha, beta) in enumerate(product(
            *[fci.cistring.make_strings(range(a), e) for e in occ]))}
    order = [addr[i | k, j | l] for (i, j), (k, l) in product(*masks)]
    c[order, :] = np.kron(left['ci'], right['ci'])
    return dict(h=h, eri=g, nact=a, nclosed=p, nelec=occ, enuc=left['enuc']+right['enuc'], ci=c)


def unitary(size, seed):
    rng = np.random.default_rng(seed)
    return np.linalg.qr(rng.normal(size=(size,)*2)+1j*rng.normal(size=(size,)*2))[0]


def rotate(inp, u):
    return dict(inp, ci=inp['ci'] @ u)


def run(device):
    def solve(inp, **opts):
        return dyall.solve(**inp, device=device, **opts)
    # Check every sector on an open-shell, nonsymmetric interacting problem.
    case = fixture()
    h0, blocks = oracle(case, 7.)
    row = solve(case, s=7.)
    require(len(blocks) == 8 and blocks.keys() == row['sectors'].keys(), 'incomplete classes')
    out = dict(device=device, oracle={k: compare(row['sectors'][k], v) for k, v in blocks.items()})
    out['h0'] = compare(row['h0'], h0)
    out['total'] = compare(row['heff'], h0+sum(blocks.values()))
    out['eig'] = state_check(row['energies'], np.linalg.eigvalsh(h0+sum(blocks.values())))
    out['stream'] = compare(row['heff'], solve(case, s=7., tile_mib=.002)['heff'])
    out['fused_tiles'] = row['fused_tiles']
    require(device == 'cpu' or row['fused_tiles'] > 0, 'missed real two-state fused path')
    for key, other in [('df', solve(fixture(df=True), s=7.)),
                       ('generic', solve(case, s=7., fused=False))]:
        out[key] = {k: compare(other['sectors'][k], v) for k, v in blocks.items()}
        out[key]['stats'] = compare(np.array(list(other['diagnostics'].values())),
                                    np.array(list(row['diagnostics'].values())))
    # A complete singlet subspace is invariant under spin reversal. Force exact parity.
    sym = fixture(p=1, a=2, nv=2, occ=(1, 1))
    sym['ci'] = np.array([[1., 0., 0.], [0., .5**.5, 0.], [0., .5**.5, 0.], [0., 0., 1.]])
    sh, sb = oracle(sym, 100.)
    out['spin_pairs'] = compare(solve(sym)['heff'], sh+sum(sb.values()))
    u = unitary(2, 23)
    mixed = solve(rotate(case, u), s=7.)
    out['complex_rotation'] = {k: compare(mixed[k], u.conj().T @ row[k] @ u)
                               for k in ['h0', 'heff', 'delta']}
    out['rotation_sectors'] = {k: compare(mixed['sectors'][k], u.conj().T @ v @ u)
                               for k, v in row['sectors'].items()}
    out['rotation_eig'] = state_check(row['energies'], mixed['energies'])
    # Fully degenerate model and external spectra, with an off-diagonal PT2 term.
    deg = dict(h=np.array([[0., 0., .08, .02], [0., 0., .03, .07],
                           [.08, .03, .23, 0.], [.02, .07, 0., .23]]),
               eri=np.zeros((4,)*4), ci=np.eye(2), nclosed=0, nact=2, nelec=(1, 0), enuc=0.)
    mat = solve(deg)['heff']
    require(abs(mat[0, 1]) > .01, 'trivial degenerate example')
    out['degenerate_rotation'] = compare(solve(rotate(deg, u))['heff'], u.conj().T @ mat @ u)
    # Two independent active systems. Include both a distinct and an identical spectator.
    frag = [fixture(seed=i, p=1, a=2, nv=1, occ=(1, 1)) for i in [5, 37]]
    out['size'] = {}
    for second, name in enumerate(('identical', 'different')):
        x, y = frag[0], frag[second]
        hx, hy = solve(x)['heff'], solve(y)['heff']
        expected = np.kron(hx, np.eye(2)) + np.kron(np.eye(2), hy)
        u = unitary(4, second)
        pair = solve(rotate(fragments(x, y), u))
        out['size'][name] = dict(matrix=compare(pair['heff'], u.conj().T @ expected @ u),
                                 **state_check(pair['energies'], np.linalg.eigvalsh(expected)))
    # Isolated intruder in an exact one-electron problem. Sweep both signs and zero.
    out['intruder'] = []
    for s in (10., 100., 1000.):
        for d in (-.5, -.01, -1.e-12, 0., 1.e-12, .01, .5):
            h = np.array([[0., 0., .04], [0., -.3, 0.], [.04, 0., d]])
            inp = dict(h=h, eri=np.zeros((3,)*4), ci=np.eye(2), nclosed=0,
                       nact=2, nelec=(1, 0), enuc=0.)
            test = solve(inp, s=s)
            expected = -.04**2*(-np.expm1(-s*d*d)/d if d else 0.)
            obs = test['delta'][0, 0]
            require(abs(obs-expected) < 1.e-13 and test['amplitude_norm'] <= .04*np.sqrt(s),
                    'pole or wrong regularization')
            require(abs(test['damped_weight'] - .04**2*np.exp(-s*d*d)) < 1.e-12,
                    'unsafe intruder diagnostic')
            if not d:
                try:
                    solve(inp, s=s, max_damped_fraction=.1)
                except ValueError as err:
                    require('strong damping' in str(err), 'wrong error for resonant coupling')
                else:
                    raise AssertionError('exact pole escaped optional rejection')
            out['intruder'].append(dict(s=s, gap=d, shift=float(obs),
                                        damped_fraction=test['damped_fraction'],
                                        damped_weight=test['damped_weight']))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    record = run(args.device)
    if args.output:
        with args.output.open('x') as stream:
            json.dump(record, stream, allow_nan=False, indent=2)
            stream.write('\n')
    print('all checks passed', record['device'], record['total'], record['size'])
