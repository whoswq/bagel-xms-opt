"""Singlet ethylene intersections on a two-angle slice through Mori & Martínez, Table S6."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pyscf
from pyscf import fci, gto, mcscf, scf
from pyscf.lib.parameters import BOHR
import scipy
from scipy.optimize import root
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dyall


# Å, Table S6 of the SI to DOI 10.1021/ct300892t. The order is C C H H H H.
BASE = np.array([
    [-.6931771, -.3072145,  .5346537],
    [-.0762887, -.1111525, -.6817546],
    [ .7857993,  .5366361, -.8594554],
    [-.1462716, -.3301262, 1.4685536],
    [-.7847976,  .8422256,  .3736875],
    [-.5065084, -.4646734, -1.6119805],
])
METHODS = ('casscf', 'shared', 'full')
S, ETA = 100., 1.e-4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def geometry(q):
    """Rigid CH2 rotations in radians. The two pivots are the two separate carbons."""
    xyz = BASE.copy()
    for angle, c, hh, axis in ((q[0], 1, [2, 5], BASE[1]-BASE[0]),
                               (q[1], 0, [3, 4], BASE[4]-BASE[3])):
        r = Rotation.from_rotvec(angle * axis / np.linalg.norm(axis))
        xyz[hh] = BASE[c] + r.apply(BASE[hh]-BASE[c])
    return xyz


class Singlets(fci.direct_spin0.FCISolver):
    """Exact spin-adapted CAS(2,2), including at degeneracies."""
    def kernel(self, h1, eri, norb, nelec, ci0=None, ecore=0, **kw):
        require(norb == 2 and tuple(nelec) == (1, 1), 'expected CAS(2,2)')
        addr, h = fci.direct_spin1.pspace(h1, eri, norb, nelec, np=4)
        require(np.array_equal(addr, np.arange(4)), 'unexpected determinant order')
        x = np.array([[1., 0., 0.], [0., 2**-.5, 0.], [0., 2**-.5, 0.], [0., 0., 1.]])
        e, v = np.linalg.eigh(x.T @ h @ x)
        self.converged = [True] * 3
        return e+ecore, [(x@col).reshape(2, 2) for col in v.T]


def casscf(xyz, seed=None):
    options = dict(atom=list(zip('CCHHHH', xyz)), basis='6-31g*', cart=False,
                   unit='Angstrom', verbose=0)
    mol = gto.M(spin=0, **options)
    if seed is None:
        # The triplet supplies the two singly occupied frontier orbitals only.
        triplet = scf.ROHF(gto.M(spin=2, **options)).run(conv_tol=1.e-12)
        require(triplet.converged, 'triplet orbital guess did not converge')
        mo = triplet.mo_coeff
    else:
        # Project the converged origin, then orthonormalize in core-active-virtual order.
        mo = scf.addons.project_mo_nr2nr(seed.mol, seed.mo_coeff, mol)
        gram = mo.T @ mol.intor_symmetric('int1e_ovlp') @ mo
        mo = np.linalg.solve(np.linalg.cholesky(gram), mo.T).T
    mc = mcscf.CASSCF(scf.RHF(mol), 2, 2)
    mc.fcisolver = Singlets(mol)
    mc.state_average_([1/3]*3)
    mc.conv_tol = 1.e-12
    mc.conv_tol_grad = 1.e-7
    mc.max_cycle_macro = 100
    mc.kernel(mo)
    if not mc.converged and seed is None and not np.array_equal(xyz, BASE):
        return casscf(xyz, seed=casscf(BASE))
    require(mc.converged and mc.ncore == 7, f'SA3-CASSCF failed at {xyz}')
    mc.reseeded = seed is not None
    return mc


@dataclass
class Frame:
    mol: gto.Mole
    mo: np.ndarray
    e: np.ndarray
    ci: np.ndarray

    @property
    def gap(self):
        return self.e[1]-self.e[0]


def overlap(a, b, crosscheck=False):
    """Overlap of all three 16-electron states, including core-active mixing."""
    s = a.mo.T @ gto.intor_cross('int1e_ovlp', a.mol, b.mol) @ b.mo
    # Each spin has seven doubly occupied orbitals and one active electron.
    ids = np.array([list(range(7)) + [k] for k in (7, 8)])
    minors = np.linalg.det(s[ids[:, None, :, None], ids[None, :, None, :]])
    out = np.einsum('aij,bkl,ik,jl->ab', a.ci, b.ci, minors, minors)
    if crosscheck:
        # Expand into the complete eight-of-nine spin-string basis for PySCF.
        occupied = fci.cistring.gen_occslst(range(9), 8)
        pos = [np.flatnonzero((occupied == row).all(axis=1))[0] for row in ids]

        def expand(frame):
            c = np.zeros((3, 9, 9))
            c[:, np.asarray(pos)[:, None], pos] = frame.ci
            return c

        ref = np.array([[fci.addons.overlap(i, j, 9, (8, 8), s=s)
                         for j in expand(b)] for i in expand(a)])
        require(np.linalg.norm(out-ref) < 1.e-12, 'Slater overlap cross-check failed')
    return out


def transport(center, state):
    # Only the two lowest singlets enter this polar transport. The third state is
    # retained in the Hamiltonian, the diagonalization and the Berry sign checks.
    u, sv, vh = np.linalg.svd(overlap(center, state)[:2, :2])
    require(sv[-1] > .90, 'poorly overlapping two-state spaces')
    q = u @ vh
    h = (q * np.array([-.5, .5]) * state.gap) @ q.T
    return np.array([h[0, 0] - h[1, 1], 2*h[0, 1]]), sv[-1]


def solve(data, method, s=S, eta=ETA):
    return dyall.solve(**data, contraction=method, s=s, eta=eta, device='cpu')


def point(xyz, audit):
    mc = casscf(xyz)
    data = dyall.cas_input(mc)
    mo = mc.mo_coeff[:, :9].copy()
    ci = np.asarray(mc.ci)
    cas = Frame(mc.mol, mo, np.asarray(mc.e_states), ci)
    grad = np.linalg.norm(mc.get_grad())
    spin = max(abs(fci.spin_op.spin_square0(v, 2, (1, 1))[0]) for v in ci)
    require(spin < 1.e-10 and grad < 1.e-6, 'wrong spin or unconverged orbital gradient')
    frames = {'casscf': cas}
    stats = dict(orbital_gradient=grad, spin_squared=spin, reseeded=mc.reseeded)
    for name in ('shared', 'full'):
        r = solve(data, name)
        e, v, h = r['energies'], r['vectors'], r['heff']
        require(np.linalg.norm(r['h0']-np.diag(cas.e)) < 1.e-9, 'model root mismatch')
        require(np.linalg.norm(h-h.T) < 1.e-12 and np.linalg.norm(v.T@v-np.eye(3)) < 1.e-12
                and np.linalg.norm(h@v-v*e) < 1.e-12, 'inconsistent eigensystem')
        frames[name] = Frame(mc.mol, mo, e, np.einsum('ji,jab->iab', v, ci))
        stats[name+'_damped_fraction'] = r['damped_fraction']
        stats[name+'_amplitude_norm'] = r['amplitude_norm']
        stats[name+'_residual_Eh'] = r['residual']
    for name, frame in frames.items():
        require(frame.gap >= 0 and frame.e[2]-frame.e[1] > .05, 'unresolved third singlet')
    stats['energy_diff_Eh'] = max(abs(frames['shared'].e-frames['full'].e))
    stats['gap_diff_Eh'] = abs(frames['shared'].gap-frames['full'].gap)
    audit.append(stats)
    return frames


def locate(evaluate, name):
    ref = evaluate(np.zeros(2))[name]
    sol = root(lambda q: transport(ref, evaluate(q)[name])[0], [0., 0.],
               tol=1.e-8, options=dict(eps=1.e-7, maxfev=40))
    # A geometry is accepted by the physical residual, including when the
    # optimizer cannot improve sub-picohartree roundoff near the origin.
    require(np.linalg.norm(sol.fun) < 1.e-9 and evaluate(sol.x)[name].gap < 1.e-9,
            f'{name} center search failed: {sol.message}')
    return sol.x, int(sol.status)


def circle(center, path, inside, radius=None):
    links, plane, sv = [], [], []
    for i, frame in enumerate(path):
        link = overlap(path[i-1], frame, crosscheck=(i == 0))
        links.append(link.diagonal())
        d, sigma = transport(center, frame)
        plane.append(d)
        sv.append(sigma)
    plane, links = np.asarray(plane), np.asarray(links)
    z = plane[:, 0]+1j*plane[:, 1]
    require(min(abs(z)) > 1.e-6 and abs(links).min() > .90, 'under-resolved loop')
    winding = abs(np.angle(np.roll(z, -1)/z).sum()/(2*np.pi))
    signs = np.prod(np.sign(links), axis=0).astype(int).tolist()
    require(signs == ([-1, -1, 1] if inside else [1, 1, 1]), 'wrong Berry signs')
    require(abs(winding-int(inside)) < 1.e-8, 'wrong winding')
    row = dict(berry_signs=signs, abs_winding=winding, min_abs_link=abs(links).min(),
               min_subspace_overlap=min(sv), gap_range_Eh=[min(abs(z)), max(abs(z))])
    if radius:
        k = len(path)//4
        j = (plane[[0, k]]-plane[[2*k, 3*k]]).T/(2*radius)
        slopes = np.linalg.svd(j, compute_uv=False)
        require(slopes[-1] > .001, 'rank-deficient two-angle section')
        row.update(gaps_Eh=abs(z).tolist(), slopes_Eh_per_rad=slopes.tolist())
    return row


def diagnostics(q, rng):
    data = dyall.cas_input(casscf(geometry(q)))
    unitary, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j*rng.normal(size=(3, 3)))
    rotated = dict(data, ci=data['ci'] @ unitary)
    covariance = {}
    for name in ('shared', 'full'):
        a, b = solve(data, name), solve(rotated, name)
        err = np.linalg.norm(unitary.conj().T @ a['heff'] @ unitary-b['heff'])
        de = max(abs(a['energies']-b['energies']))
        require(err < 1.e-12*np.linalg.norm(a['heff']) and de < 1.e-9,
                'unitary model covariance failed')
        covariance[name] = dict(heff_residual_Eh=err, energy_error_Eh=de)
    scan = []
    for s, eta in [(S, ETA), (25., ETA), (400., ETA), (S, 1.e-5), (S, 1.e-3)]:
        r = solve(data, 'shared', s, eta)
        scan.append(dict(s=s, eta=eta, energies_Eh=r['energies'].tolist(),
                         gap_Eh=np.diff(r['energies'])[0], damped_fraction=r['damped_fraction'],
                         abs_heff01_in_casscf_basis_Eh=abs(r['heff'][0, 1])))
    return dict(unitary=covariance, shared_scan=scan)


def cartesian(center, xyz, name):
    """Finite differences of both transported gap components in all 18 directions."""
    rows, audit = [], []
    for h in (.001, .0005):
        vectors = []
        for dx in np.eye(xyz.size).reshape(-1, *xyz.shape):
            sides = []
            for sign in (1., -1.):
                frame = point(xyz+sign*h*BOHR*dx, audit)[name]
                sides.append(transport(center, frame)[0])
            vectors.append((sides[0]-sides[1])/(2*h))
        j = np.asarray(vectors).T
        slopes = np.linalg.svd(j, compute_uv=False)
        require(slopes[-1] > .001, 'rank-deficient Cartesian gap Jacobian')
        rows.append(dict(step_bohr=h, slopes_Eh_per_bohr=slopes.tolist(),
                         translation_residual_Eh_per_bohr=np.linalg.norm(j.reshape(2, 6, 3).sum(1))))
    change = max(abs(np.divide(rows[0]['slopes_Eh_per_bohr'], rows[1]['slopes_Eh_per_bohr'])-1))
    require(change < .005, 'unstable Cartesian slopes')
    result = dict(steps=rows, max_relative_change=change,
                  reseeded_points=sum(item['reseeded'] for item in audit))
    if name == 'casscf':
        # Check the finite differences against the energy-gradient difference
        # and twice the finite derivative-coupling numerator, without gap division.
        mc = casscf(xyz)
        grad, nac = mc.nuc_grad_method(), mc.nac_method()
        g0 = grad.kernel(state=0)
        require(grad.converged, 'S0 gradient failed')
        g1 = grad.kernel(state=1)
        h01 = nac.kernel(state=(0, 1), mult_ediff=True)
        require(grad.converged and nac.converged, 'S1 gradient or derivative coupling failed')
        direct = np.stack([g0-g1, 2*h01]).reshape(2, -1)
        exact = np.linalg.svd(direct, compute_uv=False)
        err = max(abs(slopes/exact-1))
        require(err < .005, 'CASSCF analytic and numerical slopes disagree')
        result.update(analytic_Eh_per_bohr=exact.tolist(), analytic_relative_error=err)
    return result


def run(n=16, radius=.005, with_cartesian=True):
    require(n >= 16 and n % 4 == 0 and radius > 0, 'invalid loop resolution or radius')
    cache, audit = {}, []
    rng = np.random.default_rng(20261221)

    def evaluate(q):
        key = tuple(q)
        if key not in cache:
            cache[key] = point(geometry(q), audit)
        return cache[key]

    origin = evaluate([0., 0.])
    report = dict(source='10.1021/ct300892t SI Table S6', basis='6-31G* (5D)',
                  system='C2H4', mo=origin['casscf'].mol.nao_nr(), nclosed=7, cas=[2, 2],
                  states=['S0', 'S1', 'S2'], weights=[1/3]*3, s=S, eta=ETA, device='cpu',
                  python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                  pyscf=pyscf.__version__, n=n, outer_radius_rad=radius, inner_radius_rad=radius/2,
                  outside_offset_rad=[1.5*radius, 0.], outside_radius_rad=radius/2,
                  origin_Eh={k: v.e.tolist() for k, v in origin.items()}, centers={})
    centers = {name: locate(evaluate, name) for name in METHODS}
    angles = np.arange(n)*2*np.pi/n
    unit = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    for name, (q, status) in centers.items():
        states = evaluate(q)
        report['centers'][name] = row = dict(
            delta_rad=q.tolist(), delta_deg=np.rad2deg(q).tolist(), root_status=status,
            coordinates_angstrom=geometry(q).tolist(), energies_Eh=states[name].e.tolist(),
            gaps_Eh={k: v.gap for k, v in states.items()}, **diagnostics(q, rng))
        for tag, r, offset in [('outer', radius, 0.), ('inner', radius/2, 0.),
                               ('outside', radius/2, 1.5*radius)]:
            path = [evaluate(x) for x in q+[offset, 0.]+r*unit]
            row[tag] = circle(states[name], [p[name] for p in path], offset == 0.,
                              r if not offset else None)
            if tag == 'inner':
                for other in METHODS:
                    if other != name:
                        inside = np.linalg.norm(q-centers[other][0]) < r
                        row['inner_'+other] = circle(states[other], [p[other] for p in path], inside)
        ratio = np.divide(row['outer']['gaps_Eh'], row['inner']['gaps_Eh'])
        row['max_nonlinearity'] = max(abs(ratio/2-1.))
        require(row['max_nonlinearity'] < .02, 'nonlinear radial splitting')
        if with_cartesian:
            row['cartesian'] = cartesian(states[name], geometry(q), name)
    report['slice_points'] = len(cache)
    report['max_on_slice'] = {k: max(item[k] for item in audit) for k in audit[0] if k != 'reseeded'}
    report['reseeded_slice_rad'] = [key for key, row in zip(cache, audit) if row['reseeded']]
    report['min_S2_S1_gap_on_slice_Eh'] = {
        name: min(p[name].e[2]-p[name].e[1] for p in cache.values()) for name in METHODS}
    report['shared_full_distance_rad'] = np.linalg.norm(centers['shared'][0]-centers['full'][0])
    report['shared_casscf_distance_rad'] = np.linalg.norm(centers['shared'][0]-centers['casscf'][0])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--n', type=int, default=16)
    parser.add_argument('--slice-only', action='store_true', help='skip the Cartesian Jacobians')
    args = parser.parse_args()
    text = json.dumps(run(n=args.n, with_cartesian=not args.slice_only), indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as out:
            print(text, file=out)
    else:
        print(text)
