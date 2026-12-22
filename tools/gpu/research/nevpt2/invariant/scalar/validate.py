"""Physical and algebraic checks for scalar.krylov on one CPU thread."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyscf
import scipy

import krylov
import dyall
import model
import verify
from audit import counterexamples as audit
from proof import check as controls

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'proof'))
from proof import recurrence


PARAMS = dict(order='balanced', eta=1.e-6, s=100., backend='moments')


def solve(data, **kwargs):
    return krylov.solve(**data, **{**PARAMS, **kwargs})


def require(value, tolerance=1.e-12):
    if not np.isfinite(value) or abs(value) > tolerance:
        raise AssertionError((value, tolerance))
    return float(value)


def error(x, y):
    return float(np.linalg.norm(x-y))


def equivariant(data):
    u = verify.unitary(data['ci'].shape[1], 803)
    r = solve(data)
    t = solve(verify.rotate(data, u))
    q = solve(data, backend='qr')
    f = dyall.solve(**data)
    name = lambda s: [i for i, value in s['profile'].items() if value['backend'] == 'qr']
    return dict(heff_rotation_Eh=require(error(t['heff'], u.conj().T @ r['heff'] @ u)),
                max_sector_rotation_Eh=require(max(
                    error(t['sectors'][k], u.conj().T @ a @ u) for k, a in r['sectors'].items())),
                energy_rotation=verify.state_check(t['energies'], r['energies']),
                vs_qr_Eh=require(error(r['heff'], q['heff'])),
                max_sector_vs_qr_Eh=require(max(error(q['sectors'][k], a)
                                                for k, a in r['sectors'].items())),
                qr_recovery=name(r), qr_recovery_rotated=name(t),
                approx_vs_full_Eh=error(r['heff'], f['heff']),
                energies_Eh=r['energies'].tolist(), full_Eh=f['energies'].tolist(),
                max_root_residual_Eh=max(i['residual'] for i in [r, t, q, f]))


def independent():
    """Check the ordered-spin tensor directly against molecular determinant matrices."""
    data = verify.fixture()
    eq = equivariant(data)
    blocks = krylov.assemble(data)
    h0, sectors = verify.oracle(data, 100.)
    out, ref = {}, solve(data)
    for label, (a, d, b, delta) in blocks.items():
        n = len(a)
        pieces = []
        for j, shift in enumerate(delta):
            v = b[:, j*n:(j+1)*n]
            # Reference diagonalization has no Krylov projection or auxiliary terms.
            w, q = np.linalg.eigh(d)
            e, u = np.linalg.eigh(a)
            z = q.T @ v @ u
            den = w[:, None]+shift-e
            f = np.divide(-np.expm1(-100.*den**2), den, out=np.zeros_like(den), where=den != 0)
            raw = z.conj().T @ (z*f)
            pieces.append(-u @ ((raw+raw.conj().T)*.5) @ u.conj().T)
        out[label] = require(error(sum(pieces), sectors[label]))
    out['2h2p'] = require(error(ref['sectors']['2h2p'], sectors['2h2p']))
    verify.require(len(out) == 8, 'missing excitation classes')
    df = solve(verify.fixture(df=True))
    return dict(ordered_uncontracted_vs_determinants_Eh=out, h0_Eh=require(error(h0, ref['h0'])),
                df_Eh=require(error(df['heff'], ref['heff'])), contracted=eq)


def contraction_orders():
    """Exercise precontracted active labels and sparse active Hamiltonian actions."""
    out = {}
    for name, p, na, nv, occ, m in (('eliminate_active', 4, 3, 6, (2, 1), 1),
                                   ('sparse', 1, 7, 1, (3, 3), 2)):
        n = p+na+nv
        rng = np.random.default_rng(87)
        f = .025*rng.standard_normal((n+2, n, n))
        f = f+f.transpose(0, 2, 1)
        h = .01*rng.standard_normal((n, n))
        h = h+h.T+np.diag([-2.]*p+[-.5]*na+[.7]*nv)
        g = np.einsum('Qpq,Qrs->pqrs', f, f)
        fc = h+2*np.einsum('pqii->pq', g[:, :, :p, :p])-np.einsum('piiq->pq', g[:, :p, :p])
        active = slice(p, p+na)
        a = dyall.active_h(fc[active, active], g[(active,)*4], occ, 2500)
        _, v = np.linalg.eigh(a)
        d = dict(h=h, eri=f, nclosed=p, nact=na, nelec=occ, enuc=0.,
                 ci=v[:, :m] @ verify.unitary(m, 211))
        direct, moments = solve(d, backend='qr'), solve(d)
        out[name] = dict(dimension=len(a), model_residual_Eh=direct['residual'],
                         heff_Eh=require(error(direct['heff'], moments['heff'])),
                         sectors_Eh={k: require(error(t, moments['sectors'][k]))
                                     for k, t in direct['sectors'].items()})
    return out


def spin():
    out = {}
    for a in (3, 4):
        x, y = (solve(d) for d in audit.triplet(a))
        out[f'triplet_{a}'] = dict(
            total_Eh=require(float(x['energies'][0]-y['energies'][0])),
            sectors_Eh={k: require(float(a[0, 0]-y['sectors'].get(k, np.zeros((1, 1)))[0, 0]))
                        for k, a in x['sectors'].items()})
    for name, test in [('doublet_quartet', audit.mixed()),
                       ('singlet_quintet', audit.mixed(5, (2, 2)))]:
        r = solve(test)
        out[name] = dict(coupling_Eh=require(abs(r['heff'][0, 1])),
                         largest_sector_Eh=require(max(abs(v[0, 1]) for v in r['sectors'].values())),
                         **equivariant(test))
    return out


def opposite(data):
    a = data['nact']
    up, down = data['nelec']
    verify.require(up == down+1, 'doublet required')
    return dict(data, nelec=(down, up), ci=model.raising(a, (down, up)).T @ data['ci'])


def coupled(left, right):
    ab = verify.fragments(left, opposite(right))
    ba = verify.fragments(opposite(left), right)
    plus = model.raising(ab['nact'], ab['nelec'])
    sign = -np.sign(np.vdot(plus @ ab['ci'], plus @ ba['ci']))
    singlet = dict(ab, ci=(ab['ci']+sign*ba['ci'])/np.sqrt(2.))
    require(np.linalg.norm(plus @ singlet['ci']), 1.e-10)
    return singlet, verify.fragments(left, right)


def h3_pair():
    left, right = recurrence.radical(.71), recurrence.radical(1.13)
    singlet, triplet = coupled(left, right)
    return left, right, verify.rotate(singlet, verify.unitary(4, 71)), triplet


def product(left, right, rotate_orbitals=False, eta=1.e-6):
    """Compare both S=0 and S=1 to the same Kronecker sum in complex model frames."""
    aa, bb = solve(left, eta=eta), solve(right, eta=eta)
    h = np.kron(aa['heff'], np.eye(len(bb['heff'])))+np.kron(np.eye(len(aa['heff'])), bb['heff'])
    out = dict(eta=eta, fragment_sum_Eh=np.linalg.eigvalsh(h).tolist())
    for name, pair in zip(('singlet', 'triplet'), coupled(left, right)):
        if rotate_orbitals:
            pair = audit.transform(pair)
        u = verify.unitary(len(h), 71)
        data = verify.rotate(pair, u)
        val = solve(data, eta=eta)
        expected = u.conj().T @ h @ u
        full = dyall.solve(**data)
        out[name] = dict(matrix_Eh=require(error(val['heff'], expected)),
                         eigenvalues=verify.state_check(val['energies'], np.linalg.eigvalsh(h)),
                         energies_Eh=val['energies'].tolist(), residual_Eh=val['residual'],
                         approx_vs_full_Eh=error(val['heff'], full['heff']))
    return out


def guards():
    bad = []
    for options in (dict(order=0), dict(order='auto'), dict(eta=0.), dict(s=-10.),
                    dict(max_mib=.0001), dict(max_dim=1), dict(backend='unknown')):
        try:
            solve(verify.fixture(), **options)
        except ValueError as exc:
            bad.append(str(exc))
        else:
            raise AssertionError(options)
    data = dict(h=np.zeros((3, 3)), eri=np.zeros((3,)*4), nclosed=0, nact=2, nelec=(1, 0),
                ci=np.eye(2), enuc=0.)
    require(np.linalg.norm(solve(data)['heff']))
    data['h'][0, 2] = data['h'][2, 0] = .04
    limit = solve(data)
    require(float(np.linalg.norm(limit['delta'])))
    return dict(rejected=bad, exact_pole_damping=limit['damped_fraction'],
                exact_pole_coupling_Eh=limit['coupling_norm'])


def run():
    size = {}
    for n, occ in ((2, (1, 0)), (3, (2, 1))):
        x = audit._cas(n, occ)[0]
        size[f'{sum(occ)}e'] = product(x, x)
        size[f'{sum(occ)}e_all_orbitals'] = product(x, x, rotate_orbitals=True)
    # Stress the auxiliary block instead of relying on a vanishing eta.
    x = audit._cas(2, (1, 0))[0]
    size['large_eta'] = product(x, x, rotate_orbitals=True, eta=.1)
    a, b, sg, tr = h3_pair()
    size['H3+H3'] = product(a, b)
    size['H3+H3_identical_rotated'] = product(a, a, rotate_orbitals=True)
    lih = controls.monomer(1.6)
    return dict(settings=PARAMS, versions=dict(pyscf=pyscf.__version__, numpy=np.__version__,
                                               scipy=scipy.__version__),
                size=size, spin=spin(), integral_oracle=independent(), guards=guards(),
                contraction_orders=contraction_orders(),
                H3=equivariant(a), LiH=equivariant(lih),
                H3_pair_singlet=equivariant(sg), H3_pair_triplet=equivariant(tr))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    data = json.dumps(run(), indent=2, sort_keys=True, allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(data)
    else:
        print(data, end='')
