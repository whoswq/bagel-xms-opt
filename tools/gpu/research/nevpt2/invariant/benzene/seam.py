"""Local S0/S1 test starting from the published benzene MECI1 geometry."""
import argparse
from pathlib import Path
import json
from functools import lru_cache

import numpy as np
import pyscf
from pyscf import gto, scf, lib, fci

from common import Pair, dyall, gap_vector, loop, optimize, require, spectrum, validate


def reference():
    return np.loadtxt(Path(__file__).with_name('meci1.xyz'), skiprows=2, usecols=(1, 2, 3))/lib.param.BOHR


def mol_at(xyz, basis):
    return gto.M(atom=list(zip('CCCCCCHHHHHH', xyz)), basis=basis, unit='Bohr', verbose=0)


def invsqrt(m):
    e, u = np.linalg.eigh(m)
    require(e.min() > 1.e-8, 'singular trial subspace')
    return (u/np.sqrt(e)) @ u.T


def local_pi(xyz, mol):
    # The ring is puckered. Take each normal from its two C-C bonds.
    c = xyz[:6]
    z = np.cross(c-np.roll(c, 1, axis=0), np.roll(c, -1, axis=0)-c)
    z /= np.linalg.norm(z, axis=1)[:, None]
    m = mol_at(xyz, 'sto-3g')
    p = np.zeros((m.nao, 6))
    for idx, (a, symbol, n, v) in enumerate(m.ao_labels(fmt=False)):
        if symbol == 'C' and n == '2p':
            p[idx, a] = z[a, 'xyz'.index(v)]
    p = p @ invsqrt(p.T @ m.intor_symmetric('int1e_ovlp') @ p)
    return p.T @ gto.intor_cross('int1e_ovlp', m, mol)


def anchor(xyz, basis):
    mol = mol_at(xyz, basis)
    mf = scf.RHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-7)
    require(mf.converged, 'starting RHF failed')
    proj = local_pi(xyz, mol)
    occ, virt = mf.mo_coeff[:, :21], mf.mo_coeff[:, 21:]
    u, a, _ = np.linalg.svd(occ.T @ proj.T, full_matrices=True)
    v, b, _ = np.linalg.svd(virt.T @ proj.T, full_matrices=True)
    print('projected singular values', a, b, flush=True)
    guess = np.hstack((occ @ u[:, 3:], occ @ u[:, :3], virt @ v))
    mc = optimize(mf, guess, 2)
    val = np.linalg.svd(proj @ mc.mo_coeff[:, 18:24], compute_uv=False)
    print('active projections', val, 'energies', mc.e_states, flush=True)
    return mc, val


def inspect(mc):
    h1, core = mc.get_h1eff()
    all_e, _ = spectrum(h1, mc.get_h2eff(), core)
    require(max(abs(all_e[:2]-mc.e_states)) < 1.e-9, 'inconsistent reference spectrum')
    s2 = [float(fci.spin_op.spin_square0(v, 6, (3, 3))[0]) for v in mc.ci]
    require(max(map(abs, s2)) < 1.e-9, 'wrong spin')
    data = dyall.cas_input(mc)
    results = {'casscf': Pair(mc.mol, mc.mo_coeff, data['ci'], all_e[:2])}
    audit = dict(next_CAS_gap_Eh=float(all_e[2]-all_e[1]), max_spin_squared=max(map(abs, s2)))
    for mode in ('full', 'shared'):
        ans = dyall.solve(**data, contraction=mode)
        results[mode] = Pair(mc.mol, mc.mo_coeff, data['ci'] @ ans['vectors'], ans['energies'])
        audit[mode] = dict(residual=float(ans['residual']), damped_fraction=ans['damped_fraction'])
    return results, audit


def displaced(mc, xyz):
    # The transported orbitals only initialize the SA2 optimization.
    mol = mol_at(xyz, mc.mol.basis)
    seed = mc.mo_coeff
    guess = seed @ invsqrt(seed.T @ mol.intor_symmetric('int1e_ovlp') @ seed)
    return optimize(scf.RHF(mol), guess, 2)


def directions(mc, xyz):
    """Use 72 independently optimized displacements, no analytical derivative couplings."""
    def frame(ref):
        ci = np.column_stack([v.ravel() for v in ref.ci])
        return Pair(ref.mol, ref.mo_coeff, ci, np.asarray(ref.e_states))

    center = frame(mc)

    def vector(x):
        v, sv = gap_vector(center, frame(displaced(mc, x)))
        require(sv > .99, 'reference pair lost while defining the plane')
        return v

    h = .001
    cart = np.eye(36).reshape(36, 12, 3)
    jac = np.column_stack([(vector(xyz+h*d)-vector(xyz-h*d))/(2*h) for d in cart])
    translations = [np.tile(u, (12, 1)) for u in np.eye(3)]
    rotations = [np.cross(u, xyz-xyz.mean(axis=0)) for u in np.eye(3)]
    rigid, _ = np.linalg.qr(np.array(translations+rotations).reshape(6, 36).T)
    jac -= (jac @ rigid) @ rigid.T
    _, s, vt = np.linalg.svd(jac, full_matrices=False)
    print('branching', s, flush=True)
    return vt.reshape(2, 12, 3), s


def locate(evaluate, key, guess):
    """Broyden iterations in two physical coordinates, using transported CASSCF-state mixtures."""
    base = evaluate(0., 0.)[key]

    def fun(x):
        f, sigma = gap_vector(base, evaluate(*x)[key])
        require(sigma > .85, 'lost model overlap')
        return f

    eye = np.eye(2) * .001
    jac = np.column_stack([(fun(d)-fun(-d))/.002 for d in eye])
    x = np.asarray(guess, dtype=float)
    f = fun(x)
    for _ in range(18):
        if np.linalg.norm(f) < 1.e-9:
            break
        dx = np.linalg.solve(jac, -f)
        require(np.linalg.norm(x+dx) < .3, 'outside local slice')
        x = x + dx
        nxt = fun(x)
        jac += np.outer(nxt-f-jac@dx, dx)/(dx@dx)
        f = nxt
    print(key, 'root (bohr)', x, 'gap (Eh)', np.linalg.norm(f), flush=True)
    require(np.linalg.norm(f) < 1.e-9, 'root solver failed')
    return x


def test(nsteps, basis, plane):
    xyz = reference()
    mc0, proj = anchor(xyz, basis)
    if plane is None:
        directions0, response = directions(mc0, xyz)
        for d in directions0:
            if d.flat[np.argmax(abs(d))] < 0.:
                d *= -1
        axis_info = dict(anchor_fd_singular_Eh_per_bohr=response.tolist(), axis_stencil_points=72)
    else:
        source = json.loads(plane.read_text())
        directions0 = np.asarray(source['axes'])
        require(directions0.shape == (2, 12, 3) and
                np.linalg.norm(directions0.reshape(2, 36) @ directions0.reshape(2, 36).T - np.eye(2)) < 1.e-10,
                'expected orthonormal Cartesian directions')
        axis_info = dict(plane_basis=source['basis'], axis_stencil_points=0)
    diagnostics = []

    def geometry(x, y):
        return xyz + x*directions0[0] + y*directions0[1]

    @lru_cache(maxsize=None)
    def evaluate(x, y):
        if x == y == 0.:
            mc = mc0
        else:
            mc = displaced(mc0, geometry(x, y))
        pairs, audit = inspect(mc)
        require(audit['next_CAS_gap_Eh'] > .05, 'third reference state too close')
        diagnostics.append(audit)
        return pairs

    first = evaluate(0., 0.)
    source = {k: pair.e.tolist() for k, pair in first.items()}
    report = dict(pyscf=pyscf.__version__, basis=basis, cas=[6, 6], weights=[.5, .5], source_Eh=source,
                  anchor_projection_singular=proj.tolist(), axes=directions0.tolist(),
                  crossings={}, **axis_info)
    roots = {}
    for key in first:
        guess = roots['full'] if key == 'shared' else np.zeros(2)
        x = roots[key] = locate(evaluate, key, guess)
        target = evaluate(*x)
        state = target[key]
        report['crossings'][key] = dict(xy_bohr=x.tolist(), E_Eh=state.e.tolist(),
            coordinates_angstrom=(geometry(*x)*lib.param.BOHR).tolist(),
            gaps_at_point_Eh={k: float(np.diff(v.e)[0]) for k, v in target.items()}, loops=[])
    theta = np.arange(nsteps)*2*np.pi/nsteps
    steps = np.column_stack([np.cos(theta), np.sin(theta)])
    for key, x in roots.items():
        state = evaluate(*x)[key]
        for r in (.01, .005):
            pairs = [evaluate(*(x+r*d))[key] for d in steps]
            out = loop(state, pairs, r)
            print(key, r, out['berry_signs'], out['slopes_Eh_per_bohr'], flush=True)
            validate(out, True)
            report['crossings'][key]['loops'].append(dict(radius_bohr=r, **out))
    # The published source itself lies outside each small disk for this method.
    report['control'] = {}
    require(all(np.linalg.norm(x) > .005 for x in roots.values()), 'source loop would enclose a root')
    off = [evaluate(*(.005*d)) for d in steps]
    for key in roots:
        out = loop(first[key], [p[key] for p in off], None)
        validate(out, False)
        report['control'][key] = dict(radius_bohr=.005, **out)
    report.update(converged_points=len(diagnostics),
                  min_next_CAS_gap_Eh=min(a['next_CAS_gap_Eh'] for a in diagnostics),
                  max_spin_squared=max(a['max_spin_squared'] for a in diagnostics),
                  max_residual=max(a[k]['residual'] for a in diagnostics for k in ['full', 'shared']),
                  max_damped_fraction=max(a[k]['damped_fraction'] for a in diagnostics for k in ['full', 'shared']))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--basis', choices=['sto-3g', '6-31g'], default='sto-3g')
    parser.add_argument('--plane', type=Path, help='reuse the Cartesian axes in a prior seam report')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(args.steps >= 8 and args.steps % 4 == 0, 'use 8 or more points divisible by four')
    answer = test(args.steps, args.basis, args.plane)
    with args.output.open('x') as stream:
        json.dump(answer, stream, indent=2, allow_nan=False)
        stream.write('\n')
