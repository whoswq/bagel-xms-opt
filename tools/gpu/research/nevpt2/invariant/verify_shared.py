"""Independent checks on the shared contraction and its sparse active operator."""
import argparse
import json
from itertools import combinations_with_replacement, product
from pathlib import Path

import numpy as np
from pyscf import fci
from scipy.linalg import block_diag

import dyall
from verify import compare, fixture, fragments, require, rotate, state_check, unitary


def spin_operators(xp):
    case = fixture()
    h, g = case['h'][:3, :3], case['eri'][:3, :3, :3, :3]
    out = {}
    for ne in product(range(4), repeat=2):
        dim = dyall.dimension(3, ne)
        _, exact = fci.direct_spin1.pspace(h, g, 3, ne, np=dim)
        op = dyall.SpinHamiltonian(h, g, ne, 100, xp)
        got = dyall._host(op @ xp.eye(dim))
        out[str(ne)] = compare(got, exact)
    return out


def string_images(xp):
    """Exercise the CUDA bit kernel even with tiny spaces that normally use CPU tables."""
    errors = []
    inp = fixture()
    a, occ, c = inp['nact'], inp['nelec'], inp['ci']
    for nh, nv in product(range(3), repeat=2):
        for h in combinations_with_replacement([0, 1], nh):
            for v in combinations_with_replacement([0, 1], nv):
                target = tuple(occ[k]+h.count(k)-v.count(k) for k in (0, 1))
                ops = tuple(dyall.operators(a, h, v))
                if not ops or not all(0 <= n <= a for n in target) or not 0 < nh+nv < 4:
                    continue
                expected = dyall.apply_strings(a, occ, target, ops, c)
                got = dyall.device_images(a, occ, target, ops, c, xp)
                errors.append(compare(dyall._host(got), expected))
    return errors


def projector(xp):
    """Compare QR with SVD in the explicitly enlarged space, including duplicate columns."""
    rng = np.random.default_rng(46)
    dim, m = 10, 2
    u = unitary(dim, 123)
    c = u[:, :m]
    spectrum = np.linspace(-.3, 2., dim)
    e = spectrum[:m]
    h = (u*spectrum) @ u.conj().T
    img = rng.normal(size=(7, dim, m)) + 1j*rng.normal(size=(7, dim, m))
    img[0], img[-1] = c, img[3]
    out = {}
    for kind in ('neutral', 'fermion', 'source'):
        same = kind == 'neutral'
        v = None
        cols = img
        if same:
            cols = img[1:]
        if kind == 'source':
            v = rng.normal(size=(3, len(img)))
            cols = np.concatenate([img[:2], np.einsum('xa,akj->xkj', v, img)])
        z = np.hstack(list(cols))
        if same:
            z -= c @ (c.conj().T @ z)
        tail = np.kron(np.eye(len(cols)), np.diag(e))
        for eta in (1.e-2, 1.e-4):
            q, _, _ = np.linalg.svd(np.vstack((z, eta*np.eye(len(tail)))), full_matrices=False)
            if same:
                q = np.column_stack([q, np.vstack((c, np.zeros((len(tail), m))))])
            small = q.conj().T @ block_diag(h, tail) @ q
            # Compare the Hermitian function itself, not arbitrary eigenvector phases.
            w, b = np.linalg.eigh(small)
            y = q[:dim] @ b
            expected = (y*np.exp(-w*w)) @ y.conj().T
            wa, ya = dyall.shared_projection(xp.asarray(h), xp.asarray(img), c, e, same,
                                             xp.asarray(v) if v is not None else None, 2, eta, xp)
            wa, ya = map(dyall._host, (wa, ya))
            out[kind+str(eta)] = compare((ya*np.exp(-wa*wa)) @ ya.conj().T, expected)
    return out


def pole_shift(d, s, eta):
    # There is one physical determinant. The rows of the source decompose
    # into two orthogonal groups with model energies 0 and -0.3. Choose the
    # first column parallel to Z and the other in its nullspace.
    a = np.hypot(1., .04)
    r = np.hypot(a, 1.)
    q = np.hypot(r, eta)
    physical = np.array([r/q, 0.])
    second = np.array([eta/q, a])/r
    # The external orbital energy d shifts both the physical and auxiliary parts.
    e, v = np.linalg.eigh(d*np.eye(2)-.3*np.outer(second, second))
    w = np.divide(-np.expm1(-s*e*e), e, where=e != 0., out=np.zeros_like(e))
    return -np.sum((.04*physical @ v)**2*w)


def run(device):
    xp = dyall._array_module(device)
    out = dict(device=device, spin=spin_operators(xp), projection=projector(xp))
    if device == 'cuda':
        out['images'] = string_images(xp)

    def solve(data, **opts):
        return dyall.solve(**data, contraction='shared', device=device, **opts)

    inp = fixture()
    ref = solve(inp, s=7.)
    u = unitary(2, 23)
    test = solve(rotate(inp, u), s=7.)
    out['rotation'] = compare(test['heff'], u.conj().T @ ref['heff'] @ u)
    out['rotation_states'] = state_check(ref['energies'], test['energies'])
    require(len(ref['sectors']) == 8, 'missing excitation classes')
    out['rotation_sectors'] = {k: compare(u.conj().T @ v @ u, test['sectors'][k])
                               for k, v in ref['sectors'].items()}
    out['df'] = compare(solve(fixture(df=True), s=7.)['heff'], ref['heff'])
    out['stream'] = compare(solve(inp, s=7., tile_mib=.002, fused=False)['heff'], ref['heff'])
    # At degeneracy the individual eigenvectors are arbitrary; compare the full matrix.
    deg = dict(h=np.array([[0., 0., .08, .02], [0., 0., .03, .07],
                           [.08, .03, .23, 0.], [.02, .07, 0., .23]]),
               eri=np.zeros((4,)*4), ci=np.eye(2), nclosed=0, nact=2, nelec=(1, 0), enuc=0.)
    out['degenerate'] = compare(solve(rotate(deg, u))['heff'], u.conj().T @ solve(deg)['heff'] @ u)
    out['size'] = {}
    for j, name in ((5, 'identical'), (37, 'different')):
        x, y = [fixture(seed=i, p=1, a=2, nv=1, occ=(1, 1)) for i in (5, j)]
        pair, w = fragments(x, y), unitary(4, j)
        for eta in (1.e-4, .1):
            # A large auxiliary weight also tests spectator energy cancellation.
            aa, bb = solve(x, eta=eta), solve(y, eta=eta)
            expected = np.kron(aa['heff'], np.eye(2))+np.kron(np.eye(2), bb['heff'])
            rot = solve(rotate(pair, w), eta=eta)
            out['size'][name+str(eta)] = dict(matrix=compare(rot['heff'], w.conj().T @ expected @ w),
                                              **state_check(rot['energies'], np.linalg.eigvalsh(expected)))
    out['intruder'] = []
    for s in (10., 100., 1000.):
        for d in (-.5, -.01, -1.e-12, 0., 1.e-12, .01, .5):
            h = np.array([[0., 0., .04], [0., -.3, 0.], [.04, 0., d]])
            a = dict(h=h, eri=np.zeros((3,)*4), ci=np.eye(2), nclosed=0,
                     nact=2, nelec=(1, 0), enuc=0.)
            result = solve(a, s=s)
            require(result['amplitude_norm'] <= .04*np.sqrt(s), 'unbounded amplitude')
            expected = pole_shift(d, s, result['eta'])
            require(abs(result['delta'][0, 0]-expected) < 1.e-12, 'incorrect contracted pole shift')
            if abs(d) <= 1.e-12:
                require(result['damped_fraction'] > .99, 'missing diagnostic')
                try:
                    solve(a, s=s, max_damped_fraction=.1)
                except ValueError as exc:
                    require('strong damping' in str(exc), 'wrong error for intruder')
                else:
                    raise AssertionError('optional strong-damping rejection failed')
            out['intruder'].append(dict(gap=d, s=s, shift=float(result['delta'][0, 0]),
                                        analytical_shift=float(expected),
                                        damped_fraction=result['damped_fraction']))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = run(args.device)
    if args.output:
        with args.output.open('x') as stream:
            json.dump(result, stream, allow_nan=False, indent=2)
            stream.write('\n')
    print('all checks passed', args.device, result['rotation'], result['size'])
