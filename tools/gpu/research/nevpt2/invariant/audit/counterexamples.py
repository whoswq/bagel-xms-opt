"""Deterministic CPU examples for the raw and spin-resolved Dyall solvers."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pyscf import fci
from scipy.linalg import block_diag

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dyall
import verify
import model


def _cas(a, occ, seed=13):
    """Return all roots of the physical CAS block in a molecular determinant basis."""
    x = verify.fixture(seed, 1, a, 1, occ, 1)
    n = len(x['h'])
    ne = tuple(i+1 for i in occ)
    nh, _, cas = verify.embed(n, 1, a, ne)
    full = fci.direct_spin1.pspace(x['h'], x['eri'], n, ne, np=len(nh))[1]
    e, v = np.linalg.eigh(full[np.ix_(cas, cas)])
    return x, e, v


def triplet(a=4):
    """Return dictionaries for the same triplet at M_S=+1 and M_S=0."""
    x, ex, vx = _cas(a, (2, 0))
    y, ey, vy = _cas(a, (1, 1))
    k, = np.flatnonzero(abs(ey-ex[0]) < 1.e-10)
    x['ci'], y['ci'] = vx[:, :1], vy[:, k:k+1]
    assert abs(fci.spin_op.spin_square(y['ci'].reshape(a, a), a, (1, 1))[0]-2.) < 1.e-10
    return x, y


def mixed(a=4, occ=(2, 1)):
    """First eigenstates of S=1/2 vs 3/2 or S=0 vs 2 in the same M_S sector."""
    x, _, v = _cas(a, occ)
    sa = dyall.dimension(a, (occ[0], 0))
    spin = np.array([fci.spin_op.spin_square(c.reshape(sa, -1), a, occ)[1] for c in v.T])
    keep = [np.flatnonzero(abs(spin-j) < 1.e-8)[0] for j in ((2, 4) if occ[0] != occ[1] else (1, 5))]
    x['ci'] = v[:, keep]
    return x


def transform(data):
    """Rotate separated closed, active and virtual spaces and co-rotate CI by minors."""
    rng = np.random.default_rng(101)
    n, a, p = len(data['h']), data['nact'], data['nclosed']
    q = [np.linalg.qr(rng.normal(size=(j, j)))[0] for j in (p, a, n-a-p)]
    u = block_diag(*q)

    def wedge(count):
        idx = [np.flatnonzero([int(mask) & (1 << i) for i in range(a)])
               for mask in fci.cistring.make_strings(range(a), count)]
        return np.array([[np.linalg.det(q[1][np.ix_(i, j)]) for j in idx] for i in idx])

    rep = np.kron(*(wedge(k) for k in data['nelec']))
    g = np.einsum('pqrs,pi,qj,rk,sl->ijkl', data['eri'], u, u, u, u, optimize=True)
    return dict(data, h=u.T @ data['h'] @ u, eri=g, ci=rep.T @ data['ci'])


def singlets():
    x, _, v = _cas(2, (1, 1))
    keep = [i for i, c in enumerate(v.T)
            if fci.spin_op.spin_square(c.reshape(2, 2), 2, (1, 1))[0] < 1.e-8]
    x['ci'] = v[:, keep[:2]]
    return x


def uncorrelated():
    """One electron with a common external state. No density-dependent Fock terms."""
    h = np.array([[0., 0., .10], [0., .03, .08], [.10, .08, .4]])
    return dict(h=h, eri=np.zeros((3,)*4), ci=np.eye(2), nact=2, nclosed=0,
                nelec=(1, 0), enuc=0.)


def size(data, solve):
    h = solve(**data)['heff']
    expect = np.kron(h, np.eye(2))+np.kron(np.eye(2), h)
    pair = verify.fragments(data, data)
    u = verify.unitary(4, 19)
    mixed = solve(**verify.rotate(transform(pair), u))
    missing = solve(**dict(pair, ci=pair['ci'][:, :3]))
    closure = model.separated(data, data, np.eye(4)[:, :3].reshape(2, 2, 3),
                              contraction=mixed['contraction'], device='cpu')
    q = closure['embedding']
    e3 = np.linalg.eigvalsh(expect)[:3]
    return dict(product_rotated=float(np.linalg.norm(mixed['heff']-u.conj().T @ expect @ u)),
                restored=float(np.linalg.norm(closure['heff']-q.conj().T @ expect @ q)),
                absent_principal=float(np.linalg.norm(missing['heff']-expect[:3, :3])),
                absent_spectrum=float(np.max(abs(missing['energies']-e3))))


def spin_coupled(a, occ, contraction):
    """Equal separated doublets. Couple them to S=0 or S=1 using the same orbitals."""
    up, _, _ = _cas(a, occ)
    na = dyall.dimension(a, (occ[0], 0))
    down = dict(up, nelec=occ[::-1], ci=up['ci'].reshape(na, -1).T.reshape(-1, 1))
    ab = verify.fragments(up, down)
    ba = verify.fragments(down, up)
    plus = model.raising(2*a, ab['nelec'])
    sign = -np.sign(np.sum((plus @ ab['ci'])*(plus @ ba['ci'])))
    v = (ab['ci']+sign*ba['ci'])/np.sqrt(2.)
    if np.linalg.norm(plus @ v) > 1.e-10:
        raise AssertionError('Failed to prepare coupled singlet')

    def energy(data):
        return float(model.solve_spin(**data, contraction=contraction, device='cpu')['energies'][0])

    expected = 2*energy(up)
    return dict(singlet=energy(dict(ab, ci=v))-expected,
                triplet=energy(verify.fragments(up, up))-expected)


def spin(solve):
    out = {}
    for a in (3, 4):
        x, y = map(lambda data: solve(**data), triplet(a))
        out[f'triplet_{a}'] = dict(total=float((x['heff']-y['heff'])[0, 0]),
                                  sectors={k: float((x['sectors'][k]-y['sectors'][k])[0, 0])
                                           for k in x['sectors'].keys() & y['sectors'].keys()})
    for label, data in [('doublet_quartet', mixed()), ('singlet_quintet', mixed(5, (2, 2)))]:
        row = solve(**data)
        out[label] = dict(total=abs(float(row['heff'][0, 1])),
                          sectors={k: abs(float(v[0, 1])) for k, v in row['sectors'].items()})
    return out


def model_cut(solve):
    h = np.array([[0., 0., .1], [0., 0., 0.], [.1, 0., .4]])
    inputs = dict(h=h, eri=np.zeros((3,)*4), nact=2, nclosed=0, nelec=(1, 0), enuc=0.)
    shifts = []
    for col in np.eye(2):
        row = solve(**inputs, ci=col[:, None])
        shifts.append(float(row['delta'][0, 0]))
    h[1, 1] = 1.e-9
    row = solve(**inputs, ci=np.ones((2, 1))/np.sqrt(2.))
    return dict(exact_degeneracy=shifts, residual=float(row['residual']),
                near_degeneracy=float(row['delta'][0, 0]))


def cubic_crossing():
    """For an exactly soluble four-orbital example the finite-s PT2 slope vanishes."""
    s, d = 100., .3
    fprime = 2.*s*np.exp(-s*d*d)+np.expm1(-s*d*d)/d**2
    b = np.sqrt(-1./fprime)

    def sample(x, y):
        a = np.array([[x, y], [y, -x]])
        h = np.block([[a, b*np.eye(2)], [b*np.eye(2), d*np.eye(2)]])
        row = dyall.solve(h, np.zeros((4,)*4), 0, 2, (1, 0), 0., np.eye(2),
                          s=s, device='cpu', contraction='full')
        return row, np.linalg.eigvalsh(h)[:2]

    radii = []
    for r in (1.e-2, 5.e-3, 2.5e-3, 1.25e-3):
        result, exact = sample(r, 0.)
        corrected_gap = float(np.ptp(result['energies']))
        radii.append(dict(r=r, gap=corrected_gap, gap_over_r=corrected_gap/r,
                          exact_gap_over_r=float(np.ptp(exact))/r))
    states, phase = [], []
    for theta in np.linspace(0., 2.*np.pi, 24, endpoint=False):
        result, _ = sample(1.e-2*np.cos(theta), 1.e-2*np.sin(theta))
        h = result['heff']
        phase.append(complex(h[0, 0]-h[1, 1], 2.*h[0, 1]))
        states.append(result['vectors'][:, 0])
    angles = np.unwrap(np.angle(phase+[phase[0]]))
    overlap = np.einsum('ij,ij->i', states, np.roll(states, -1, axis=0))
    return dict(b=float(b), d=d, s=s, exact_limit=float(1.+d/np.sqrt(d*d+4*b*b)),
                winding=float((angles[-1]-angles[0])/(2.*np.pi)), minimum_overlap=float(min(abs(overlap))),
                berry_sign=int(np.prod(np.sign(overlap))), radii=radii)


def hidden_resonance():
    h = np.array([[0., 0., .1, 0.], [0., 0., 0., 1.e-4],
                  [.1, 0., 1., 0.], [0., 1.e-4, 0., 0.]])
    row = dyall.solve(h, np.zeros((4,)*4), 0, 2, (1, 0), 0., np.eye(2),
                      device='cpu', contraction='full', max_damped_fraction=1.e-4,
                      inspect_resonance=True)
    return dict(fraction=float(row['damped_fraction']), resonant_shift=float(row['delta'][1, 1]),
                residual_norm=float(row['resonance']['norm']),
                exact_resonant_splitting=float(np.ptp(np.linalg.eigvalsh(h[1::2, 1::2]))))


def lifted():
    def solve(data):
        return model.solve_spin(**data, contraction='shared', device='cpu')['heff']

    a, b = map(solve, triplet())
    out = dict(triplet_difference=float((a-b)[0, 0]))
    for label, data in [('doublet_quartet', mixed()), ('singlet_quintet', mixed(5, (2, 2)))]:
        row = solve(data)
        u = verify.unitary(2, 71)
        diff = solve(verify.rotate(data, u))-u.conj().T @ row @ u
        out[label] = dict(coupling=abs(float(row[0, 1])), rotated=float(np.linalg.norm(diff)))
    return out


def scale_source():
    out = []
    for b in (.1, .2):
        h, eta = np.array([[0., b], [b, .4]]), .1
        row = dyall.solve(h, np.zeros((2,)*4), 0, 1, (1, 0), 0., np.eye(1),
                          device='cpu', contraction='shared', eta=eta)
        ratio = float(row['delta'][0, 0]/b**2)
        theory = np.expm1(-100*.4**2)/.4*(1+b*b)/(1+b*b+eta*eta)
        assert abs(ratio-theory) < 1.e-12
        out.append(dict(b=b, eta=eta, correction_over_b2=ratio))
    return out


def run():
    out = {}
    for kind in ('full', 'shared'):
        def solve(**data):
            return dyall.solve(**data, contraction=kind, device='cpu', s=100., eta=1.e-4)

        out[kind] = dict(spin=spin(solve), correlated=size(singlets(), solve),
                         coupled_1e=spin_coupled(2, (1, 0), kind),
                         coupled_3e=spin_coupled(3, (2, 1), kind),
                         one_electron=size(uncorrelated(), solve), model_cut=model_cut(solve))
        for key in ('one_electron', 'correlated'):
            if max(out[kind][key][k] for k in ('product_rotated', 'restored')) > 1.e-12:
                raise AssertionError('Complete product covariance failed')
    out['lifted'] = lifted()
    if abs(out['lifted']['triplet_difference']) > 1.e-12:
        raise AssertionError('Spin lift failed to identify the same triplet')
    for k in ('doublet_quartet', 'singlet_quintet'):
        if max(out['lifted'][k].values()) > 1.e-12:
            raise AssertionError('Spin resolution broke spin symmetry or gauge covariance')
    out['scale_source'] = scale_source()
    out['cubic_crossing'] = cubic_crossing()
    out['hidden_resonance'] = hidden_resonance()
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rendered = json.dumps(run(), indent=2, sort_keys=True, allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end='')
