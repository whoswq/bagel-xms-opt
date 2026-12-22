"""Analytic gradient and physical-graph coupling tests. No gradients from differences."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from pyscf import fci, gto

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytic import pt, sacasscf, sa_refs, exterior
import dyall
import response
from scalar import krylov
import verify as v


def direct(data, s=7.0):
    """Independent molecular determinant Hamiltonian and physical amplitude solve."""
    x = pt.Surface(data, s=s)
    n, p = x.n, x.p
    occ = tuple(i + p for i in x.occ)
    nh, nv, cas = v.embed(n, p, x.a, occ)
    ne = len(nh)
    ids = {tuple(k): i for i, k in enumerate(product(*(fci.cistring.make_strings(range(n), a) for a in occ)))}
    row = [ids[tuple(k)] for k in x.masks]
    v.require(len(set(row)) == len(row), 'duplicate determinant')

    def matrix(h, g):
        return fci.direct_spin1.pspace(h, g, n, occ, np=ne)[1]

    rot = x.rot
    h, g = rot.T @ data['h'] @ rot, data['eri']
    for _ in range(4):
        g = np.tensordot(g, rot, axes=(0, 0))
    ham = matrix(h, g)
    # Reorder determinant coefficients independently, retaining the global sign.
    wave = np.zeros((ne, x.m))
    wave[row] = x.x
    model = wave[cas]
    v.compare(model @ model.T, x.c @ x.c.T)
    a = model.T @ ham[np.ix_(cas, cas)] @ model
    zero = np.zeros_like(h)
    zero[:p, :p] = np.diag(x.eps[:p])
    zero[x.o :, x.o :] = np.diag(x.eps[x.o :])
    zero[x.sl, x.sl] = x.fc[x.sl, x.sl]
    two = np.zeros_like(g)
    two[(x.sl,) * 4] = x.ga
    hd = matrix(zero, two)
    hd += np.eye(ne) * np.mean((ham - hd).diagonal()[cas])
    result = {}
    for i in range(3):
        for j in range(3):
            q = np.flatnonzero((nh == i) & (nv == j))
            if i + j == 0 or not len(q):
                continue
            e, u = np.linalg.eigh(hd[np.ix_(q, q)])
            b = ham[np.ix_(q, cas)] @ model
            amp = -u @ (response.kernel(e[:, None] - np.diag(a), s) * (u.T @ b))
            result[f'{i}h{j}p'] = v.compare(wave[q], amp)
    # Independent PySCF transition density for the orbital term.
    rho = exterior.orbital_density(x.masks, x.states, n)
    wave[row] = x.states
    dims = tuple(fci.cistring.num_strings(n, i) for i in occ)
    tr = fci.direct_spin1.trans_rdm1(wave[:, 0].reshape(dims).copy(), wave[:, 1].reshape(dims).copy(), n, occ)
    result['orbital'] = v.compare(rho[0, 1], 0.5 * (tr.T - tr))
    return result


def check_surface(data, order):
    s = pt.Surface(data, order=order)
    oracle = krylov.solve(**data, order=order) if order else dyall.solve(**data)
    agree = v.compare(s.u @ s.heff @ s.u.T, oracle['heff'])
    v.require(len(np.unique(s.masks, axis=0)) == len(s.masks), 'noncanonical embedding')
    return s, agree


def check_molecule(name, orders=(0, 3)):
    mc = sa_refs.reference(name)
    r = sacasscf.prepare(mc)
    n = mc.mol.natm
    # The water O-H displacement is not constrained to the molecular plane.
    v0 = np.zeros((n, 3))
    v0[-1] = [0.0, 0.0, 1.0] if name == 'lih' else [0.36, 0.8, 0.48]
    derivs = [r.direction(z) for z in np.eye(3 * n).reshape(-1, n, 3)]
    points = []
    for step in (0.001, 0.0005):
        for sign in (1.0, -1.0):
            y = sa_refs.reference(name, v0 * sign * step)
            cross = mc.mo_coeff.T @ gto.intor_cross('int1e_ovlp', mc.mol, y.mol) @ y.mo_coeff
            points.append((dyall.cas_input(y), cross))
    out = dict(direction=v0.tolist(), response=r.info, methods={})
    for order in orders:
        s, agree = check_surface(r.data, order)
        tangents = [s.direction(**q) for q in derivs]
        grad = np.stack([q['gradients'] for q in tangents], axis=-1).reshape(s.m, n, 3)
        nac = np.stack([q['nac'] for q in tangents], axis=-1).reshape(s.m, s.m, n, 3)
        row = out['methods'][order] = dict(
            heff=agree,
            determinants=len(s.masks),
            energies=s.energies.tolist(),
            gradients=grad.tolist(),
            nac=nac.tolist(),
            translation_residual=float(np.linalg.norm(grad.sum(axis=1))),
            antisymmetry=float(np.linalg.norm(nac + nac.swapaxes(0, 1))),
            differences=[],
        )
        v.require(row['translation_residual'] < 1.0e-8 and row['antisymmetry'] < 1.0e-10, 'invariance')
        gd = np.einsum('iap,ap->i', grad, v0)
        nd = np.einsum('ijap,ap->ij', nac, v0)
        approx = []
        for j, (data, cross) in enumerate(points):
            w = pt.Surface(data, order=order)
            link = exterior.overlap(s, w, s.rot.T @ cross @ w.rot)
            v.require(abs(link.diagonal()).min() > 0.99, 'lost state')
            approx.append((w.energies, link * np.sign(link.diagonal())))
        errors = []
        for j, h in enumerate((0.001, 0.0005)):
            dg, dn = [(a - b) / (2 * h) for a, b in zip(*approx[j * 2 : j * 2 + 2])]
            dn = 0.5 * (dn - dn.T)
            errors.append((dg - gd, dn - nd))
            row['differences'].append(
                dict(
                    step=h,
                    gradient_error=float(max(abs(dg - gd))),
                    coupling_error=float(abs((dn - nd)[0, 1])),
                )
            )
        eg, en = [float(np.max(abs((4 * b - a) / 3))) for a, b in zip(*errors)]
        row.update(richardson_gradient=eg, richardson_nac=en)
        v.require(eg < 1.0e-8 and en < 1.0e-8, 'gradient/NAC comparison failed')
    return out


def crossing():
    mc = sa_refs.reference('h3')
    r = sacasscf.prepare(mc)
    direction = np.zeros((3, 3))
    direction[0, 0] = 1.0
    der = r.direction(direction)
    checks = {}
    for k in (0, 3):
        s = pt.Surface(r.data, order=k)
        d = s.direction(**der)
        v.require(np.isnan(d['nac'][0, 1]) and np.isnan(d['gradients']).all(), 'undefined inverse gap')
        slopes = np.linalg.eigvalsh(d['numerator'])
        step = 0.0001
        e = [
            pt.Surface(dyall.cas_input(sa_refs.reference('h3', sign * step * direction)), order=k).energies
            for sign in (1.0, -1.0)
        ]
        error = float(np.max(abs((e[0] - e[1][::-1]) / (2 * step) - slopes)))
        v.require(error < 1.0e-7, 'degenerate pair response')
        checks[k] = dict(
            gap=float(np.ptp(s.energies)),
            slopes=slopes.tolist(),
            step=step,
            max_slope_error=error,
            refused_inverse_gap=True,
        )
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = dict(
        order=[0, 3],
        s=100.0,
        eta=1.0e-5,
        oracle=direct(v.fixture()),
        lih=check_molecule('lih'),
        water=check_molecule('water'),
        h3=crossing(),
    )
    text = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as f:
            print(text, file=f)
    else:
        print(text)
