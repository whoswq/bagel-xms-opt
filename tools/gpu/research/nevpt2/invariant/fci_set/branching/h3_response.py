"""Nine-coordinate response of a doublet H3 pair in a fixed asymmetric field."""
import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pyscf
from pyscf import fci, gto, mcscf, qmmm, scf
from scipy import linalg, optimize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analytic import cone, exterior, pt, sa_refs, sacasscf
from topology import h3
from verify import require

CHARGE = 0.25
S, ETA = 100., 1.e-6
ORDERS = {'k1': 1, 'balanced': 'balanced', 'full': 0}
METHODS = ('fci', 'casscf', *ORDERS)
CART = np.eye(9).reshape(9, 3, 3)
BASE = np.column_stack((2*cone.base, np.zeros(3)))
MIN_GAP = 1.e-7


def geometry(xy):
    return BASE + np.einsum('i,ijk->jk', xy, cone.modes)


def reference(xyz):
    """Use the same RHF cation seed and neutral Hamiltonian as topology/h3.py."""
    opts = dict(atom=list(zip('HHH', xyz)), basis='6-31g', unit='Bohr', verbose=0)
    mol = gto.M(spin=1, **opts)
    seed = scf.RHF(gto.M(charge=1, **opts)).run(conv_tol=1.e-13)
    require(seed.converged, 'cation seed failed')
    mf = qmmm.mm_charge(scf.ROHF(mol), [h3.POSITION], [CHARGE], unit='Bohr')
    mc = mcscf.CASSCF(mf, 3, h3.ELECTRONS)
    mc.fcisolver = h3.TwoRoots(mol)
    mc.state_average_([.5, .5])
    mc.conv_tol = 1.e-13
    mc.conv_tol_grad = 1.e-7
    mc.kernel(seed.mo_coeff)
    return sacasscf.prepare(sa_refs.refine(mc))


def hamiltonian(h, eri):
    require(len(h) == 6, 'expected six MOs')
    order, matrix = fci.direct_spin1.pspace(h, eri, 6, h3.ELECTRONS, np=90)
    require(np.array_equal(order, np.arange(90)), 'missing FCI determinant')
    return matrix


def masks(n):
    return np.array(list(product(*(fci.cistring.make_strings(range(n), k)
                                   for k in h3.ELECTRONS))))


@dataclass
class Pair:
    mol: gto.Mole
    mo: np.ndarray
    masks: np.ndarray
    states: np.ndarray
    energies: np.ndarray

    def overlap(self, other):
        ao = gto.intor_cross('int1e_ovlp', self.mol, other.mol)
        return exterior.overlap(self, other, self.mo.T @ ao @ other.mo)

    def transport(self, other):
        """Transport the two-state Hamiltonian without choosing individual signs."""
        link = self.overlap(other)
        u, singular, vt = np.linalg.svd(link)
        require(singular.min() > .95, 'lost the two-state subspace')
        q = u @ vt
        # Evaluate differences with the large scalar part removed.
        mean = other.energies.mean()
        matrix = (q * (other.energies - mean)) @ q.T
        matrix += np.eye(2) * (mean - self.energies.mean())
        return matrix, link, singular.min()


def gap_components(matrix):
    return np.array([matrix[0, 0] - matrix[1, 1], 2 * matrix[0, 1]])


def plane(matrix):
    return np.linalg.svd(gap_components(matrix), full_matrices=False)[1:]


class Point:
    def __init__(self, xyz, methods, audit):
        self.ref = ref = reference(xyz)
        data = ref.data
        h = hamiltonian(data['h'], data['eri'])
        e, states = np.linalg.eigh(h)
        ne = data['enuc']
        self.pairs = {
            'fci': Pair(ref.mol, ref.mo, masks(6), states[:, :2], e[:2] + ne),
            'casscf': Pair(ref.mol, ref.mo, masks(3), ref.c, ref.model.diagonal() + ne),
        }
        fci_residual = np.linalg.norm(h @ states[:, :2] - states[:, :2] * e[:2])
        self.third_gap = e[2] - e[1]
        require(self.third_gap > 1.e-3 and fci_residual < 1.e-11, 'FCI pair not isolated')
        spin_error = max(abs(fci.spin_op.spin_square0(z.reshape(15, 6).copy(),
                                                     6, h3.ELECTRONS)[0] - .75)
                         for z in states.T[:2])
        require(spin_error < 1.e-10, 'unexpected FCI spin')
        require(abs(ref.model[0, 1]) < 1.e-11 and abs(ref.info['spin_squared'] - .75) < 1.e-10
                and ref.model[0, 0] <= ref.model[1, 1] + 1.e-11, 'unexpected CASSCF basis')
        require(ref.info['ci_residual'] < 1.e-11 and ref.info['orbital_gradient'] < 1.e-11,
                'non-stationary reference')
        self.surfaces = {}
        for key in methods:
            if key in ORDERS:
                x = pt.Surface(data, order=ORDERS[key], eta=ETA, s=S)
                self.surfaces[key] = x
                self.pairs[key] = Pair(ref.mol, ref.mo @ x.rot, x.masks, x.states, x.energies)
        audit.append([self.third_gap, ref.info['min_singular_value'], ref.info['orbital_gradient'],
                      ref.info['ci_residual'], fci_residual, spin_error])

    def derivative(self, key, degenerate):
        """Covariant derivative L_ij = delta_ij dE_i + (E_j - E_i) d_ij."""
        ref, pair = self.ref, self.pairs[key]
        gap = np.ptp(pair.energies)
        require(gap < 1.e-10 if degenerate else gap > MIN_GAP, 'unresolved pair')
        values, residuals = [], []
        for v in CART:
            if key == 'fci':
                # Complete MO frame: choose gamma=0, retaining all moving AO terms.
                dh, dg = ref._fixed(v)
                num = pair.states.T @ hamiltonian(dh, dg) @ pair.states
                num += np.eye(2) * np.sum(v * ref.nuclear)
            else:
                rhs = ref.direction(v)
                residuals.append(ref.info['last_solve_residual'])
                if key == 'casscf':
                    # Q dC and inter-block orbital rotations have no in-pair connection.
                    num = ref.c.T @ ref._active(rhs['dh'], rhs['deri']) @ ref.c
                    num += np.eye(2) * rhs['denuc']
                else:
                    d = self.surfaces[key].direction(**rhs, min_gap=MIN_GAP)
                    num = d['numerator']
                    if degenerate:
                        require(np.isnan(d['nac'][0, 1]) and np.isnan(d['gradients']).all(),
                                'undefined adiabatic derivatives at degeneracy')
                    else:
                        require(np.isfinite(d['nac']).all() and np.isfinite(d['gradients']).all()
                                and abs(d['nac'][0, 1] * gap - num[0, 1]) < 1.e-12,
                                'inconsistent physical coupling')
            values.append(num)
        matrix = np.stack(values, axis=2)
        require(np.linalg.norm(matrix - matrix.swapaxes(0, 1)) < 1.e-11, 'asymmetric derivative')
        return matrix, max(residuals) if residuals else None


def intersection(key, audit):
    origin = Point(BASE, [key], audit).pairs[key]

    def residual(xy):
        pair = Point(geometry(xy), [key], audit).pairs[key]
        return gap_components(origin.transport(pair)[0])

    sol = optimize.root(residual, [0., 0.], tol=1.e-9, options={'eps': 1.e-8, 'maxfev': 40})
    require(sol.success and np.linalg.norm(sol.fun) < 1.e-10, f'{key} crossing search failed')
    return sol.x, int(sol.nfev)


def fd_check(xyz, point, analytic, step, degenerate, audit):
    """Two independent differences: transported matrix and, off the seam, signed states."""
    levels = {k: [] for k in analytic}
    for h in (step, step / 2):
        samples = {k: [] for k in analytic}
        for axis in CART:
            displaced = [Point(xyz + sign * h * axis, analytic.keys(), audit) for sign in (1, -1)]
            for key in analytic:
                pair = point.pairs[key]
                pp, pm = (entry.pairs[key] for entry in displaced)
                mp, op, sp = pair.transport(pp)
                mm, om, sm = pair.transport(pm)
                row = {'matrix': (mp - mm) / (2*h), 'link': min(sp, sm)}
                if not degenerate:
                    match = min(abs(op.diagonal()).min(), abs(om.diagonal()).min())
                    require(match > .99, 'ambiguous individual roots')
                    ds = (op * np.sign(op.diagonal()) - om * np.sign(om.diagonal())) / (2*h)
                    row.update(diagonal=match, gradients=(pp.energies - pm.energies) / (2*h),
                               nac=(ds[0, 1] - ds[1, 0]) / 2)
                samples[key].append(row)
        for key, rows in samples.items():
            levels[key].append({name: np.stack([r[name] for r in rows], axis=-1) for name in rows[0]})

    report = {}
    for key, exact in analytic.items():
        a, b = levels[key]
        row = report[key] = dict(steps_bohr=[step, step / 2],
                                 min_pair_singular=min(a['link'].min(), b['link'].min()))

        def errors(name, target):
            tests = [a[name], b[name], (4 * b[name] - a[name]) / 3]
            return [np.max(abs(x - target)) for x in tests]

        row['matrix_max_abs_Eh_per_bohr'] = errors('matrix', exact)
        require(row['matrix_max_abs_Eh_per_bohr'][-1] < 1.e-7, 'matrix difference failed')
        if not degenerate:
            row['min_abs_diagonal'] = min(a['diagonal'].min(), b['diagonal'].min())
            nac = exact[0, 1] / np.ptp(point.pairs[key].energies)
            row['gradient_max_abs_Eh_per_bohr'] = errors('gradients', exact[[0, 1], [0, 1]])
            row['nac_max_abs_per_bohr'] = errors('nac', nac)
            row['nac_relative_to_max_component'] = row['nac_max_abs_per_bohr'][-1] / np.max(abs(nac))
            require(row['gradient_max_abs_Eh_per_bohr'][-1] < 1.e-7
                    and row['nac_relative_to_max_component'] < 1.e-6, 'signed difference failed')
    return report


def angles(test, reference):
    return np.degrees(linalg.subspace_angles(plane(test)[1].T, plane(reference)[1].T))


def center_summary(audit):
    rows, matrices, coords = {}, {}, {}
    for key in METHODS:
        xy, calls = intersection(key, audit)
        coords[key] = xy
        xyz = geometry(xy)
        obj = Point(xyz, [key], audit)
        pair = obj.pairs[key]
        matrix, residual = obj.derivative(key, True)
        matrices[key] = matrix
        slopes = plane(matrix)[0]
        require(slopes.min() > .1, 'rank-deficient linear splitting')
        rows[key] = dict(xy_bohr=xy, root_evaluations=calls, gap_Eh=np.ptp(pair.energies),
                         mean_Eh=pair.energies.mean(), response_max_residual=residual,
                         slopes_Eh_per_bohr=slopes, L_Eh_per_bohr=matrix,
                         fd=fd_check(xyz, obj, {key: matrix}, 4.e-4, True, audit)[key])
    for key, row in rows.items():
        for label in ('fci', 'full'):
            if key == label:
                continue
            row['vs_' + label] = dict(
                distance_bohr=np.linalg.norm(coords[key] - coords[label]),
                principal_angles_deg=angles(matrices[key], matrices[label]),
                relative_slope_error=row['slopes_Eh_per_bohr'] / rows[label]['slopes_Eh_per_bohr'] - 1,
            )
    return rows


def comparison(key, pairs, matrices, target):
    ref, other = (pairs[k] for k in (target, key))
    link = ref.overlap(other)
    # Choose a single phase per electronic state, common to all nine coordinates.
    diag = link.diagonal()
    a, b = matrices[target], matrices[key]
    singular = linalg.svdvals(link)
    require(singular.min() > .95, 'lost cross-method subspace')
    common = dict(overlap=link, min_pair_singular=singular.min(), principal_angles_deg=angles(b, a))
    if np.min(abs(diag)) <= max(abs(link[0, 1]), abs(link[1, 0])):
        # Character exchange: keep the two-state test, never silently swap energy labels.
        return dict(**common, individual_roots_matched=False)
    sign = np.sign(diag).prod()
    dg = (b - a)[[0, 1], [0, 1]]
    dr, dx = a[0, 1] / np.ptp(ref.energies), sign * b[0, 1] / np.ptp(other.energies)
    return dict(
        **common, individual_roots_matched=True, relative_pair_sign=sign,
        gradient_errors_Eh_per_bohr=np.linalg.norm(dg, axis=1),
        h_error_Eh_per_bohr=np.linalg.norm(sign * b[0, 1] - a[0, 1]),
        nac_error_per_bohr=np.linalg.norm(dx - dr),
        nac_relative_error=np.linalg.norm(dx - dr) / np.linalg.norm(dr),
        nac_angle_deg=np.degrees(np.arctan2(np.linalg.norm(dx - dr * (dr @ dx) / (dr @ dr)),
                                           (dr @ dx) / np.linalg.norm(dr))),
    )


def near_summary(centers, radius, audit):
    displacement = radius * np.array([.8, -.6])
    xy = centers['fci']['xy_bohr'] + displacement
    xyz = geometry(xy)
    point = Point(xyz, METHODS, audit)
    rows, matrices = {}, {}
    for key, pair in point.pairs.items():
        matrix, residual = point.derivative(key, False)
        matrices[key] = matrix
        gap = np.ptp(pair.energies)
        nac = matrix[0, 1] / gap
        rows[key] = dict(energies_Eh=pair.energies, gap_Eh=gap, L_Eh_per_bohr=matrix,
                         response_max_residual=residual, nac_per_bohr=nac,
                         nac_norm_per_bohr=np.linalg.norm(nac))
    fd = fd_check(xyz, point, matrices, radius / 180, False, audit)
    for key, row in rows.items():
        row['fd'] = fd[key]
        for label in ('fci', 'full'):
            if key != label:
                row['vs_' + label] = comparison(key, point.pairs, matrices, label)
        if key != 'fci':
            # A separate diagnostic, never a replacement for the common-geometry result.
            offset_xy = centers[key]['xy_bohr'] + displacement
            shifted = Point(geometry(offset_xy), [key], audit)
            derivative, residual = shifted.derivative(key, False)
            pair = shifted.pairs[key]
            alignment = comparison(key, {'fci': point.pairs['fci'], key: pair},
                                   {'fci': matrices['fci'], key: derivative}, 'fci')
            row['recentered'] = dict(xy_bohr=offset_xy, energies_Eh=pair.energies,
                                     response_max_residual=residual, L_Eh_per_bohr=derivative,
                                     vs_fci=alignment)
    return dict(xy_bohr=xy, radius_bohr=radius, methods=rows)


def run():
    audit = []
    centers = center_summary(audit)
    samples = [near_summary(centers, r, audit) for r in (.004, .0005, .0001)]
    diagnostics = np.array(audit)
    return dict(
        basis='6-31g', spin=1, system='neutral H3', charge_e=CHARGE, charge_position_bohr=h3.POSITION,
        pyscf=pyscf.__version__, numpy=np.__version__, base_bohr=BASE, modes=cone.modes, eta=ETA, s=S,
        orders=ORDERS, cas=[3, 3], weights=[.5, .5], fci_determinants=90,
        intersect=centers, near=samples,
        diagnostics=dict(evaluations=len(audit), min_fci_third_gap_Eh=diagnostics[:, 0].min(),
                         min_response_singular=diagnostics[:, 1].min(),
                         max_orbital_gradient=diagnostics[:, 2].max(),
                         max_ci_residual=diagnostics[:, 3].max(),
                         max_fci_residual_Eh=diagnostics[:, 4].max(),
                         max_fci_spin_squared_error=diagnostics[:, 5].max()),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.dumps(run(), default=lambda v: v.tolist(), indent=2, allow_nan=False)
    with args.output.open('x') as f:
        print(report, file=f)
