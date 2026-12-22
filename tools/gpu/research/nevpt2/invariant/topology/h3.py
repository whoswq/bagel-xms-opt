"""Physical two-state H3 loop test with full-CI controls and cross-geometry overlaps."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pyscf
from pyscf import ao2mo, fci, gto, mcscf, qmmm, scf
from scipy.optimize import root


ELECTRONS = (2, 1)
POSITION = (3., 2., 1.)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def dense_ci(h1, eri, norb, ecore):
    """All determinants of H3 at fixed Ms. No symmetry labels or root tracking."""
    rows = math.comb(norb, 2)
    size = rows * norb
    order, h = fci.direct_spin1.pspace(h1, eri, norb, ELECTRONS, np=size)
    require(np.array_equal(order, np.arange(size)), 'incomplete FCI space')
    e, v = np.linalg.eigh(h)
    require(e[2] - e[1] > 1e-3, 'third root too close to two-state model')
    return e[:2]+ecore, [v[:, i].reshape(rows, norb).copy() for i in range(2)]


class TwoRoots(fci.direct_spin1.FCISolver):
    """Direct CAS diagonalization also in the degenerate case."""
    def kernel(self, h1, eri, norb, nelec, ci0=None, ecore=0, **kwargs):
        require(norb == 3 and tuple(nelec) == ELECTRONS, 'unexpected CAS')
        self.converged = [True, True]
        return dense_ci(h1, eri, norb, ecore)


def casscf(x, y, charge=0.):
    # Two orthonormal Cartesian distortions in bohr, orthogonal to breathing and rigid motions.
    xy = np.array([[1., 0.], [-.5, np.sqrt(.75)], [-.5, -np.sqrt(.75)]]) / np.sqrt(3)
    xyz = xy @ np.array([[2+x, y], [y, 2-x]])
    atoms = [('H', (u, v, 0.)) for u, v in xyz]
    options = dict(atom=atoms, basis='6-31g', unit='Bohr', verbose=0)
    mol = gto.M(spin=1, **options)
    # Only the initial orbital basis comes from the cation. The Hamiltonian is neutral.
    seed = scf.RHF(gto.M(charge=1, spin=0, **options)).run(conv_tol=1e-13)
    require(seed.converged, 'orbital guess failed')
    mf = scf.ROHF(mol)
    if charge:
        mf = qmmm.mm_charge(mf, [POSITION], [charge], unit='Bohr')
    mc = mcscf.CASSCF(mf, 3, ELECTRONS)
    mc.fcisolver = TwoRoots(mol)
    mc.state_average_([.5, .5])
    mc.conv_tol = 1e-13
    mc.conv_tol_grad = 1e-7
    mc.kernel(seed.mo_coeff)
    require(mc.converged and mc.ncore == 0, f'CASSCF failed at {x}, {y}')
    return mc


def overlap(a, b):
    """Many-electron overlap between neighboring pairs of states."""
    ma, ca, _, va = a
    mb, cb, _, vb = b
    s = ca.T @ gto.intor_cross('int1e_ovlp', ma, mb) @ cb
    return np.array([[fci.addons.overlap(i, j, s.shape[0], ELECTRONS, s=s)
                      for j in vb] for i in va])


def check_solver(result):
    e, v, h = (np.asarray(result[k]) for k in ('energies', 'vectors', 'heff'))
    require(e.shape == (2,) and h.shape == v.shape == (2, 2), 'two roots required')
    require(all(np.isfinite(m).all() and np.linalg.norm(m.imag) < 1e-12 for m in (e, v, h))
            and np.linalg.norm(h-h.T) < 1e-12, 'expected real symmetric effective Hamiltonian')
    require(e[1] >= e[0] and np.linalg.norm(v.T @ v-np.eye(2)) < 1e-12 and
            np.linalg.norm(h @ v - v*e) < 1e-12, 'incorrect eigensystem')
    return e.real, v.real, h.real


def point(x, y, solver, audit, rng, charge=0.):
    mc = casscf(x, y, charge)
    c = mc.mo_coeff
    full, roots = dense_ci(c.T @ mc.get_hcore() @ c, ao2mo.kernel(mc.mol, c),
                           c.shape[1], mc.energy_nuc())
    active = c[:, :mc.ncas]
    for n, states in ((mc.ncas, mc.ci), (c.shape[1], roots)):
        for ci in states:
            s2 = fci.spin_op.spin_square0(ci, n, ELECTRONS)[0]
            require(abs(s2-.75) < 1e-10, 'wrong multiplicity')
    pairs = {'casscf': (mc.mol, active, np.asarray(mc.e_states), mc.ci),
             'fci': (mc.mol, c, full, roots)}
    if solver is not None:
        e, v, h = check_solver(solver(mc, None))
        ci = np.asarray(mc.ci)
        rot, _ = np.linalg.qr(rng.normal(size=(2, 2)))
        rot[:, 0] *= rng.choice([-1., 1.])
        mixed = np.einsum('ji,jab->iab', rot, ci)
        er, _, hr = check_solver(solver(mc, list(mixed)))
        delta = np.linalg.norm(hr-rot.T@h@rot)
        audit.append((delta, np.max(abs(er-e))))
        require(delta <= max(np.linalg.norm(h)*1e-12, 1e-12) and
                np.max(abs(er-e)) <= 1e-9, 'rotation covariance failed')
        pairs['dyall'] = (mc.mol, active, e, np.einsum('ji,jab->iab', v, ci))
    return pairs


def traceless(center, frame):
    """Transport the two-state Hamiltonian into a fixed frame and return its gap vector."""
    # The center basis is arbitrary. The polar factor removes projector shrinkage.
    u, s, vh = np.linalg.svd(overlap(center, frame))
    require(s.min() > .9, 'singular model overlaps')
    q = u @ vh
    h = (q * (frame[2] - frame[2].mean())) @ q.T
    return np.array([h[0, 0]-h[1, 1], 2*h[0, 1]]), s.min()


def loop(center, points, radius, enclosing):
    gaps, plane, links, singular = [], [], [], []
    for i, frame in enumerate(points):
        energies = frame[2]
        gaps.append(float(energies[1]-energies[0]))
        gap_vector, sv = traceless(center, frame)
        singular.append(sv)
        plane.append(gap_vector)
        links.append(overlap(points[i-1], frame).diagonal())  # includes the closing link
    links, plane = np.array(links), np.array(plane)
    signs = np.prod(np.sign(links), axis=0).astype(int).tolist()
    require(abs(links).min() > .9 and min(gaps) > 1e-6, 'under-resolved loop')
    z = plane[:, 0] + 1j*plane[:, 1]
    winding = np.angle(np.roll(z, -1)/z).sum()/(2*np.pi)
    require(signs == ([-1, -1] if enclosing else [1, 1]), 'incorrect Berry signs')
    require(abs(abs(winding)-int(enclosing)) < 1e-8, 'incorrect winding')
    out = dict(berry_signs=signs, abs_winding=abs(winding), gap_Eh=gaps,
               min_link_abs=abs(links).min(), min_center_singular_value=min(singular))
    if enclosing and radius is not None:
        k = len(points)//4
        jac = (plane[[0, k]]-plane[[2*k, 3*k]]).T/(2*radius)
        slopes = np.linalg.svd(jac, compute_uv=False)
        require(slopes[-1] > 1e-3, 'branching plane has rank less than two')
        out['slopes_Eh_per_bohr'] = slopes.tolist()
    return out


def locate(evaluate, key):
    """Solve both transported gap components in the 2D slice, independent of the sign gauge."""
    ref = evaluate(0., 0.)[key]

    def residual(xy):
        return traceless(ref, evaluate(*xy)[key])[0]

    sol = root(residual, [0., 0.], tol=1e-9, options=dict(eps=1e-8, maxfev=40))
    require(sol.success and np.linalg.norm(sol.fun) <= 1e-9, f'{key} crossing search failed')
    return sol.x


def run(solver=None, n=16, radius=.006, charge=0.):
    require(n >= 12 and n % 4 == 0 and radius > 0, 'use a multiple of four and positive radius')
    audit, samples = [], {}
    rng = np.random.default_rng(314159)

    def evaluate(x, y):
        if (x, y) not in samples:
            samples[x, y] = point(x, y, solver, audit, rng, charge)
        return samples[x, y]

    origin = evaluate(0., 0.)
    centers = {k: locate(evaluate, k) if charge else np.zeros(2) for k in origin}
    data = {}
    for key, xy in centers.items():
        states = evaluate(*xy)
        frame = states[key]
        require(abs(frame[2][1]-frame[2][0]) <= 1e-9, f'{key} split doublet pair at center')
        data[key] = row = dict(center_xy_bohr=xy.tolist(), center_Eh=frame[2].tolist(),
                               distance_to_fci_bohr=np.linalg.norm(xy-centers['fci']),
                               gaps_at_center_Eh={k: float(v[2][1]-v[2][0]) for k, v in states.items()})
        max_gap_error = 0.
        for name, r, offset in [('outer', radius, 0.), ('inner', radius/2, 0.),
                                ('outside', radius/2, 1.5*radius)]:
            path = [evaluate(xy[0]+offset+r*np.cos(t), xy[1]+r*np.sin(t))
                    for t in np.arange(n)*(2*np.pi/n)]
            row[name] = loop(frame, [p[key] for p in path], r, offset == 0.)
            ref_gaps = [p['fci'][2][1]-p['fci'][2][0] for p in path]
            max_gap_error = max(max_gap_error, np.max(abs(np.subtract(row[name]['gap_Eh'], ref_gaps))))
            if key == 'dyall' and name == 'inner':
                # Express the corrected Hamiltonian in the nondegenerate SA-CASSCF
                # eigenbasis at each point, discarding the common scalar shift.
                offdiag = []
                for p in path:
                    require(np.diff(p['casscf'][2])[0] > 1e-6, 'ambiguous CASSCF eigenbasis')
                    d, _ = traceless(p['casscf'], p['dyall'])
                    offdiag.append(.5 * abs(d[1]))
                row['inner_max_abs_heff01_in_casscf_basis_Eh'] = max(offdiag)
                if charge:
                    require(max(offdiag) > 1e-6, 'negligible coupling in the CASSCF eigenbasis')
                    for control, inside in [('casscf', False), ('fci', True)]:
                        distance = np.linalg.norm(xy-centers[control])
                        require(distance < r if inside else distance > r,
                                f'{control} center on unexpected side of Dyall loop')
                        row[f'{control}_control_on_inner'] = loop(
                            states[control], [p[control] for p in path], None, inside)
        ratios = np.array(row['outer']['gap_Eh']) / np.array(row['inner']['gap_Eh'])
        row['max_radial_nonlinearity'] = abs(ratios/2-1).max()
        require(row['max_radial_nonlinearity'] < .02, 'nonlinear radial gap on tested scales')
        row['max_gap_error_vs_fci_Eh'] = max_gap_error
    for row in data.values():
        row['max_relative_slope_error_vs_fci'] = np.max(abs(np.divide(
            row['inner']['slopes_Eh_per_bohr'], data['fci']['inner']['slopes_Eh_per_bohr']) - 1))

    report = dict(system='H3', charge=0, basis='6-31g', states=['D0', 'D1'], multiplicity=2,
                  cas=[3, 3], average_weights=[.5, .5], fci_determinants=90,
                  origin_edge_bohr=2., frame='orthonormal Cartesian, equal masses, no mass weighting',
                  external_charge_e=charge, charge_position_bohr=POSITION if charge else None,
                  points=len(samples), points_per_loop=n, outer_radius_bohr=radius,
                  inner_radius_bohr=radius/2, control_offset_bohr=[1.5*radius, 0.],
                  control_radius_bohr=radius/2, pyscf=pyscf.__version__, data=data)
    if audit:
        report.update(max_rotation_residual_Eh=np.max(audit, axis=0)[0],
                      max_rotation_energy_delta_Eh=np.max(audit, axis=0)[1])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-only', action='store_true', help='CASSCF and FCI only')
    parser.add_argument('--perturbed', action='store_true', help='add an off-axis point charge')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--s', type=float, default=100.)
    parser.add_argument('--contraction', default='full', choices=['full', 'shared'])
    parser.add_argument('--eta', type=float, default=1.e-4)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--save-input', type=Path, help='also export the first off-axis outer point as NPZ')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    fn = None
    if not args.baseline_only:
        from dyall import from_cas

        def fn(mc, ci):
            return from_cas(mc, ci=ci, s=args.s, device=args.device,
                            contraction=args.contraction, eta=args.eta)
    charge = .25 if args.perturbed else 0.
    report = run(fn, radius=.0005 if charge else .006, charge=charge)
    if args.save_input:
        from dyall import cas_input
        theta = 2*np.pi/report['points_per_loop']
        xy = report['outer_radius_bohr']*np.array([np.cos(theta), np.sin(theta)])
        xy += report['data']['dyall' if fn else 'fci']['center_xy_bohr']
        payload = cas_input(casscf(*xy, charge=charge))
        with args.save_input.open('xb') as out:
            np.savez(out, **payload)
        report['saved_xy_bohr'] = xy.tolist()
    if fn:
        report.update(device=args.device, s=args.s, contraction=args.contraction,
                      eta=args.eta if args.contraction == 'shared' else None)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as out:
            print(text, file=out)
    else:
        print(text)
