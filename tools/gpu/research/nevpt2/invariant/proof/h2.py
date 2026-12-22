"""A physical Dyall pole, active-space promotion and analytic H2 response.

Two electrons, real restricted HF orbitals, fixed atom 0, atom 1 displaced in
z (bohr). The base model is all three singlets of CAS(2,2). No CASSCF
response is assumed. The independent full Hamiltonian uses ordered alpha-beta pairs.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from pyscf import gto, scf
from pyscf.lib import param
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dyall
import model
import response
from verify import compare, require


def singlets(n):
    rows = np.eye(n*n).reshape(n, n, -1)
    return np.column_stack([(rows[i, j]+rows[j, i])/np.sqrt(2+2*(i == j))
                            for i in range(n) for j in range(i, n)])


def one(h):
    return np.kron(h, np.eye(len(h)))+np.kron(np.eye(len(h)), h)


def two(h, g):
    return one(h)+g.transpose(0, 2, 1, 3).reshape(len(h)**2, -1)


def transform(g, c):
    for _ in range(4):
        g = np.tensordot(g, c, axes=(0, 0))
    return g


def rhf(r, reference=None):
    mol = gto.M(atom=[('H', (0., 0., 0.)), ('H', (0., 0., r))],
                basis='6-31g', unit='Bohr', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-14, conv_tol_grad=1.e-11, max_cycle=150)
    require(mf.converged and np.diff(mf.mo_energy).min() > 1.e-4, 'RHF or gauge failure')
    c = mf.mo_coeff
    if reference is not None:
        m0, c0 = reference
        overlap = c0.T @ gto.intor_cross('int1e_ovlp', m0, mol) @ c
        require(np.min(abs(overlap.diagonal())) > .99, 'lost MO tracking')
        c = c*np.sign(overlap.diagonal())
    h, g = c.T @ mf.get_hcore() @ c, transform(mol.intor('int2e'), c)
    return mf, c, dict(h=h, eri=g, nact=2, nclosed=0, nelec=(1, 1),
                       enuc=mol.energy_nuc(), ci=singlets(2))


def tangent(mf, c, data):
    """Independent CP-RHF solve in the complete four-MO canonical gauge."""
    mol, grad = mf.mol, mf.nuc_grad_method()
    h, g = data['h'], data['eri']
    start, stop = mol.aoslice_by_atom()[1, 2:]
    dh_ao = c.T @ grad.hcore_generator()(1)[2] @ c
    s = -mol.intor('int1e_ipovlp')[2]
    s[:start] = s[stop:] = 0.
    bra = c.T @ s @ c
    dg = -mol.intor('int2e_ip1')[2]
    dg[:start] = dg[stop:] = 0.
    dg = dg+dg.swapaxes(0, 1)
    dg = transform(dg+dg.transpose(2, 3, 0, 1), c)
    def change(u):
        x = np.einsum('pi,pqrs->iqrs', u, g)
        x += x.swapaxes(0, 1)
        x += x.transpose(2, 3, 0, 1)
        return u.T@h+h@u, x
    def offdiag(dh, dg):
        df = dh+2*dg[:, :, 0, 0]-dg[:, 0, 0, :]
        return df[np.triu_indices(len(h), 1)]
    gauge = -.5*(bra+bra.T)
    dhg, dgg = change(gauge)
    rhs = -offdiag(dh_ao+dhg, dg+dgg)
    rotations = []
    for i, j in zip(*np.triu_indices(len(h), 1)):
        w = np.zeros_like(h)
        w[i, j], w[j, i] = 1., -1.
        rotations.append(w)
    jac = np.column_stack([offdiag(*change(w)) for w in rotations])
    coeff = np.linalg.solve(jac, rhs)
    u = gauge+np.einsum('i,ijk->jk', coeff, rotations)
    dhg, dgg = change(u)
    dh, dg = dh_ao+dhg, dg+dgg
    gamma = u+bra.T
    require(np.linalg.norm(offdiag(dh, dg)) < 1.e-12 and
            np.linalg.norm(gamma+gamma.T) < 1.e-12, 'CP-RHF residual')
    return dh, dg, grad.grad_nuc()[1, 2], gamma


def blocks(h, g):
    n = len(h)
    # Equal average of the complete three-state singlet CAS gives active 1-RDM I.
    f = h+np.einsum('pqii->pq', g[:, :, :2, :2])-.5*np.einsum('piiq->pq', g[:, :2, :2, :])
    pp = singlets(2)
    c = np.zeros((n, n, 3))
    c[:2, :2] = pp.reshape(2, 2, -1)
    hc = (two(h, g) @ c.reshape(n*n, -1)).reshape(n, n, -1)
    a = pp.T @ hc[:2, :2].reshape(4, -1)
    return a, f[2:, 2:], hc[2:, :2].reshape(-1, 3), hc[2:, 2:].reshape(-1, 3)


def response_at(mf, c, data, contraction, s=100., eta=1.e-4):
    """Independent alpha-beta assembly in a non-semicanonical external frame."""
    h, g, ci = data['h'], data['eri'], data['ci']
    dh, dg, dec, gamma = tangent(mf, c, data)
    a, f, b1, b2 = blocks(h, g)
    da, df, db1, db2 = blocks(dh, dg)
    matrix, deriv = a+data['enuc']*np.eye(3), da+dec*np.eye(3)
    for typ, b, db in [(1, b1, db1), (2, b2, db2)]:
        if typ == 1:
            x, dx, ext, dext = h[:2, :2], dh[:2, :2], f, df
            z = np.hstack([*ci.reshape(2, 2, 3), *b.reshape(-1, 2, 3)])
            dz = np.hstack([np.zeros((2, 6)), *db.reshape(-1, 2, 3)])
            mult = 2
        else:
            x, dx = np.zeros((1, 1)), np.zeros((1, 1))
            ext, dext = one(f), one(df)
            z, dz, mult = ci.reshape(1, -1), np.zeros((1, 12)), 1
        if contraction == 'shared':
            x, w, dx, dw = response.shared(a, x, z, da, dx, dz, eta)
            w, dw = (np.kron(np.eye(len(ext)), y) for y in (w, dw))
            db = dw@b+w@db
            b = w@b
        d = np.kron(ext, np.eye(len(x)))+np.kron(np.eye(len(ext)), x)
        dd = np.kron(dext, np.eye(len(x)))+np.kron(np.eye(len(ext)), dx)
        k, dk = response.block(a, d, b, da, dd, db, s)
        matrix += mult*k
        deriv += mult*dk
    connection = ci.T @ one(gamma[:2, :2]) @ ci
    e, v, slopes, nac = response.observables(matrix, deriv, connection)
    return dict(heff=matrix, derivative=deriv, vectors=v, energies=e, slopes=slopes, nac=nac)


def compare_derivatives(r, contraction):
    mf, c, data = rhf(r)
    row = response_at(mf, c, data, contraction)
    actual = dyall.solve(**data, contraction=contraction)
    result = dict(energy=compare(row['heff'], actual['heff']), analytic_dH=row['derivative'].tolist(),
                  analytic_slopes=row['slopes'].tolist(), analytic_nac=row['nac'].tolist(), fd=[])
    previous = None
    for step in (.001, .0005, .00025, .000125, .0000625):
        points = []
        for sign in (1, -1):
            mf1, c1, d1 = rhf(r+sign*step, (mf.mol, c))
            y = dyall.solve(**d1, contraction=contraction)
            ov = c[:, :2].T @ gto.intor_cross('int1e_ovlp', mf.mol, mf1.mol) @ c1[:, :2]
            link = data['ci'].T @ np.kron(ov, ov) @ d1['ci']
            link = row['vectors'].T @ link @ y['vectors']
            require(abs(link.diagonal()).min() > .99, 'lost reference root')
            points.append((y['heff'], y['energies'], link*np.sign(link.diagonal())))
        diff = [(x-y)/(2*step) for x, y in zip(*points)]
        errors = [float(np.linalg.norm(x-row[k])) for x, k in zip(diff, ('derivative', 'slopes', 'nac'))]
        result['fd'].append(dict(bohr=step, matrix=errors[0], slopes=errors[1], nac=errors[2]))
        if previous is not None:
            result['richardson'] = {k: float(np.linalg.norm((4*x-y)/3-row[k]))
                                    for x, y, k in zip(diff, previous, ('derivative', 'slopes', 'nac'))}
        previous = diff
    for key in ('matrix', 'slopes', 'nac'):
        a = np.array([q[key] for q in result['fd']])
        require(np.min(a[:3]/a[1:4]) > 3.7 and a[-1] < 3.e-8,
                f'failed centered derivative comparison: {key}')
    require(max(result['richardson'].values()) < 2.e-9, 'extrapolated response mismatch')
    return result


def pole(data):
    a, f, b, _ = blocks(data['h'], data['eri'])
    e, u = np.linalg.eigh(a)
    z, v = np.linalg.eigh(np.kron(f, np.eye(2))+np.kron(np.eye(len(f)), data['h'][:2, :2]))
    return float(z[0]-e[-1]), float(np.sqrt(2)*abs(v[:, 0]@b@u[:, -1]))


def scan(radii):
    prepared = []
    selected = set()
    threshold = .02
    for r in radii:
        mf, c, data = rhf(r)
        res = dyall.solve(**data, contraction='shared', inspect_resonance=True)
        groups = model.candidate_orbitals(res['resonance'], threshold)
        selected.update(i for g in groups if g['selected'] for i in g['indices'])
        prepared.append((mf.mol, c, data, res, groups))
    require(selected == {2}, 'unexpected promotion window')
    out = []
    previous = None
    for r, (mol, c, data, res, groups) in zip(radii, prepared):
        # Reuse exactly the same window over this scan; check orbital identity by overlap below.
        new, rot = model.promote_singlets(data, res['resonance'], selected, 3)
        promoted = c @ rot[:, 2]
        overlap = None
        if previous is not None:
            m0, v0 = previous
            overlap = float(abs(v0 @ gto.intor_cross('int1e_ovlp', m0, mol) @ promoted))
            require(overlap > .98, 'lost promoted orbital')
        previous = mol, promoted
        fci_space = singlets(4)
        h = fci_space.T @ two(data['h'], data['eri']) @ fci_space
        e, v = np.linalg.eigh(h)
        target = e[:3]+data['enuc']
        exact = fci_space @ v[:, :3]
        gap, coupling = pole(data)
        row = dict(bohr=r, angstrom=r*param.BOHR, gap_Eh=gap, coupling_Eh=coupling,
                   adjacent_orbital_overlap=overlap,
                   undamped_term_Eh=None if abs(gap) < 1.e-10 else -coupling**2/gap,
                   fci_Eh=target.tolist(), fci_next_gap_Eh=float(e[3]-e[2]), clusters=groups)
        for label, inputs, frame in [('base', data, np.eye(4)), ('expanded', new, rot)]:
            active = frame[:, :inputs['nact']]
            basis = np.kron(active, active) @ inputs['ci']
            val = dict(target_weights=np.sum((basis.T@exact)**2, axis=0).tolist())
            for mode in ('full', 'shared'):
                result = dyall.solve(**inputs, contraction=mode, inspect_resonance=True)
                val[mode] = dict(energies_Eh=result['energies'].tolist(),
                                 errors_Eh=(result['energies']-target).tolist(),
                                 residual_Eh=result['resonance']['norm'],
                                 damped_fraction=result['damped_fraction'])
            val['s_scan'] = [dyall.solve(**inputs, contraction='shared', s=s)['energies'].tolist()
                             for s in (25., 100., 400.)]
            row[label] = val
        require(row['expanded']['target_weights'][-1] > .95 and
                row['base']['target_weights'][-1] < .2, 'unexpected root assignment')
        for mode in ('shared', 'full'):
            base, newval = (row[k][mode] for k in ('base', 'expanded'))
            require(base['residual_Eh'] > threshold > newval['residual_Eh'] and
                    abs(newval['errors_Eh'][-1]) < .01, 'unexpected promotion response')
            if abs(gap) < 1.e-10:
                try:
                    dyall.solve(**data, contraction=mode, max_residual_norm=threshold)
                except ValueError as exc:
                    require('residual norm' in str(exc), 'unexpected exception')
                    base['rejected'] = True
                else:
                    raise AssertionError('accepted resonant unexpanded space')
        out.append(row)
    require(out[0]['gap_Eh'] < 0 < out[-1]['gap_Eh'] and
            any(r['undamped_term_Eh'] is None and r['coupling_Eh'] > .03 for r in out),
            'expected a coupled pole')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = brentq(lambda r: pole(rhf(r)[2])[0], 1.2, 1.35, xtol=1.e-13)
    radii = [root+x for x in (-.08, -.04, -.01, -.001, -.0001, 0., .0001, .001, .01, .04, .08)]
    report = dict(system='H2', basis='6-31g', zero_bohr=root, zero_angstrom=root*param.BOHR,
                  s=[25., 100., 400.], eta=.0001, promotion_limit_Eh=.02, nroots=3,
                  scan=scan(radii), response={m: compare_derivatives(root, m) for m in ['full','shared']})
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as stream:
            print(text, file=stream)
    else:
        print(text)
