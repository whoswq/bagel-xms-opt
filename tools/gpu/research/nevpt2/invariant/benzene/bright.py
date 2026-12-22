"""The bright benzene singlet doublet on a radial E2g slice. No symmetry constraints."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import fci, gto, lib, mcscf, scf

from common import Pair, dyall, loop, many_body, optimize, require, spectrum, validate

BONDS = (1.3913, 1.0809)  # Angstrom. doi:10.1021/jacs.3c03109
ROOTS = 8


def molecule(x, y, basis):
    cc, ch = np.asarray(BONDS)/lib.param.BOHR
    theta = np.arange(6)*np.pi/3
    u = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(6)])
    radial = (x*np.cos(2*theta) + y*np.sin(2*theta))/np.sqrt(6.)
    atoms = [(a, tuple(r*v)) for a, rr in [('C', cc+radial), ('H', cc+ch+radial)] for r, v in zip(rr, u)]
    return gto.M(atom=atoms, basis=basis, unit='Bohr', verbose=0)


def orbitals(x, y, basis):
    mol = molecule(x, y, basis)
    mf = scf.RHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-7)
    require(mf.converged, 'RHF failed')
    # Project the six minimal carbon pz functions onto occupied and virtual
    # RHF spaces separately. Keep three occupied and three valence virtuals.
    ref = molecule(x, y, 'sto-3g')
    z = [i for i, (_, atom, name, axis) in enumerate(ref.ao_labels(fmt=False))
         if atom == 'C' and name == '2p' and axis == 'z']
    vals, vec = np.linalg.eigh(ref.intor_symmetric('int1e_ovlp')[np.ix_(z, z)])
    proj = (vec/np.sqrt(vals)) @ vec.T @ gto.intor_cross('int1e_ovlp', ref, mol)[z] @ mf.mo_coeff
    occ = np.argsort(-np.sum(proj[:, :21]**2, axis=0))[:3]
    virt, singular, _ = np.linalg.svd(proj[:, 21:].T, full_matrices=True)
    require(singular[2] > .8 and singular[3] < .5, 'unclear virtual pi subspace')
    mo = mf.mo_coeff.copy()
    mo[:, 21:] = mo[:, 21:] @ virt
    mo = mcscf.sort_mo(mcscf.CASSCF(mf, 6, 6), mo, sorted(occ) + [21, 22, 23], base=0)
    mc = optimize(mf, mo, ROOTS)
    forbidden = [i for i, (_, _, name, axis) in enumerate(mol.ao_labels(fmt=False))
                 if not (name.endswith('p') and axis == 'z')]
    leakage = np.linalg.norm(mc.mo_coeff[forbidden, 18:24])
    require(leakage < 1.e-5, 'non-pi active orbitals')
    return mc, float(leakage)


def characterize(pair, ground):
    """Representation traces under C6 and inversion, for s/p basis sets."""
    mol = pair.mol
    s = mol.intor_symmetric('int1e_ovlp')
    labels = mol.ao_labels(fmt=False)
    out = {}
    for label, shift, r in [('C6', 1, np.array([[.5, -np.sqrt(.75), 0.], [np.sqrt(.75), .5, 0.], [0., 0., 1.]])),
                            ('inversion', 3, -np.eye(3))]:
        a = np.zeros_like(s)
        for j, (idx, atom, name, axis) in enumerate(labels):
            target = (idx//6)*6+(idx+shift)%6
            if name.endswith('s'):
                a[labels.index((target, atom, name, axis)), j] = 1.
            else:
                require(name.endswith('p'), 'rotation supports s,p only')
                for row, v in zip('xyz', r[:, 'xyz'.index(axis)]):
                    a[labels.index((target, atom, name, row)), j] = v
        require(np.linalg.norm(a.T@s@a-s) < 1.e-10, 'wrong AO transformation')
        t = many_body(pair, pair, s@a)
        out[label] = dict(trace=float(np.trace(t)), orthogonality=float(np.linalg.norm(t.T@t-np.eye(2))),
                          ground=float(many_body(ground, ground, s@a)[0, 0]))
        require(abs(out[label]['ground']-1) < 1.e-7 and
                abs(out[label]['trace']-(1 if shift == 1 else -2)) < 1.e-7 and
                out[label]['orthogonality'] < 1.e-7, 'unexpected irrep')
    return out


def point(x, y, basis):
    mc, leakage = orbitals(x, y, basis)
    inp = dyall.cas_input(mc)
    c = inp['ci']
    h1, core = mc.get_h1eff()
    all_e, _ = spectrum(h1, mc.get_h2eff(), core)
    e = np.asarray(mc.e_states)
    require(max(abs(all_e[:ROOTS]-e)) < 1.e-9, 'active spectrum mismatch')
    boundary = all_e[ROOTS]-e[-1]
    require(boundary > 1.e-3, 'truncated model multiplet')
    s2 = np.array([fci.spin_op.spin_square0(v, 6, (3, 3))[0] for v in mc.ci])
    require(max(abs(s2)) < 1.e-9, 'unexpected spin')
    active = mc.mo_coeff[:, 18:24]
    mu = active.T @ mc.mol.intor_symmetric('int1e_r', comp=3) @ active
    dip = np.asarray([np.einsum('xpq,qp->x', mu, fci.direct_spin1.trans_rdm1(mc.ci[0], v, 6, (3, 3)))
                      for v in mc.ci])
    f = (2./3.)*(e-e[0])*np.sum(dip**2, axis=1)
    bright = np.sort(np.argsort(-f)[:2])
    require(min(f[bright]) > .5 and np.linalg.svd(dip[bright, :2], compute_uv=False)[-1] > 1.,
            'bright pair lost')
    audit = dict(pi_leakage=leakage, max_spin_squared=float(max(abs(s2))),
                 boundary_Eh=float(boundary), max_residual=0., min_pair_weight=1.)
    pairs, ids, isolation = {}, {}, {}
    center = x == y == 0.
    if center:
        audit.update(oscillator_strengths=f.tolist(), next_cas_roots_Eh=all_e[ROOTS:ROOTS+3].tolist(),
                     roots_Eh={}, characters={})
    for method in ('casscf', 'full', 'shared'):
        if method == 'casscf':
            en, mix = e, np.eye(ROOTS)
        else:
            out = dyall.solve(**inp, contraction=method)
            en, mix = out['energies'], out['vectors']
            audit['max_residual'] = max(audit['max_residual'], float(out['residual']))
        weight = np.sum(mix[bright]**2, axis=0)
        q = np.sort(np.argsort(-weight)[:2])
        i, j = q
        require(j == i+1 and i > 0 and j+1 < len(en) and min(weight[q]) > .8,
                'bright pair is not isolated inside model')
        ids[method] = q.tolist()
        isolation[method] = float(min(en[i]-en[i-1], en[j+1]-en[j]))
        require(isolation[method] > 1.e-3, 'nearby root')
        audit['min_pair_weight'] = min(audit['min_pair_weight'], float(min(weight[q])))
        pairs[method] = Pair(mc.mol, mc.mo_coeff, c @ mix[:, q], en[q])
        if center:
            require(en[j]-en[i] < 1.e-9, 'lifted degeneracy')
            audit['roots_Eh'][method] = en.tolist()
            g = Pair(mc.mol, mc.mo_coeff, c @ mix[:, :1], en[:1])
            audit['characters'][method] = characterize(pairs[method], g)
    audit.update(indices=ids, isolation_Eh=isolation)
    return pairs, audit


def test(basis, n, control):
    center, first = point(0., 0., basis)
    audits = [first]
    out = dict(basis=basis, roots=ROOTS, cc_ch_angstrom=BONDS, center=first, loops=[])
    print(basis, 'center', first['indices'], first['isolation_Eh'], flush=True)
    for r, offset in [(.02, 0.), (.01, 0.)] + ([(.01, .03)] if control else []):
        pts = []
        for i in range(n):
            angle = i*2*np.pi/n
            pairs, audit = point(offset+r*np.cos(angle), r*np.sin(angle), basis)
            require(audit['indices'] == first['indices'], 'pair changed rank')
            pts.append(pairs)
            audits.append(audit)
        data = dict(radius_bohr=r, x_offset_bohr=offset)
        for method in center:
            result = loop(center[method], [p[method] for p in pts], r if not offset else None)
            print(method, r, offset, result['berry_signs'], result.get('slopes_Eh_per_bohr'), flush=True)
            validate(result, not offset)
            data[method] = result
        out['loops'].append(data)
    out.update(pyscf=pyscf.__version__, converged_points=len(audits),
               max_pi_leakage=max(a['pi_leakage'] for a in audits),
               max_spin_squared=max(a['max_spin_squared'] for a in audits),
               max_residual=max(a['max_residual'] for a in audits),
               min_boundary_Eh=min(a['boundary_Eh'] for a in audits),
               min_pair_weight=min(a['min_pair_weight'] for a in audits),
               min_isolation_Eh={k: min(a['isolation_Eh'][k] for a in audits) for k in center})
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis', choices=['sto-3g', '6-31g'], required=True)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--control', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(args.steps >= 8 and args.steps % 4 == 0, 'use 8 or more points divisible by four')
    report = test(args.basis, args.steps, args.control)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
