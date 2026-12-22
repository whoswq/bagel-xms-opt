"""DF SA3 ethylene. Project the 18-coordinate analytic branching plane onto the two angular variables."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pyscf import gto, mcscf, scf
from scipy.linalg import subspace_angles

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from analytic import adjoint, pt, sa_refs, sacasscf
from cubic import Cubic
from ethylene.twist import BASE as ORIGIN, geometry
from verify import require, state_check

BOHR = 0.52917721067


def reference(q):
    delta = json.loads((BASE / 'ethylene/cpu.json').read_text())['centers']['shared']['delta_rad']
    xyz = geometry(q + delta)
    mol = gto.M(atom=list(zip('CCHHHH', xyz / BOHR)), basis='6-31g*', unit='Bohr', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit').run(conv_tol=1.0e-13, max_cycle=200)
    require(mf.converged, 'RHF not converged')
    mc = mcscf.CASSCF(mf, 2, 2).density_fit(auxbasis='cc-pvdz-jkfit')
    mc.fcisolver = sa_refs._ExactSinglet(mol)
    mc.state_average_([1.0 / 3] * 3)
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1.0e-10, 1.0e-6, 100
    mc.kernel()
    sa_refs.refine(mc)
    tangent = np.zeros((2, 6, 3))
    for j, c, hh, axis in ((0, 1, [2, 5], ORIGIN[1] - ORIGIN[0]), (1, 0, [3, 4], ORIGIN[4] - ORIGIN[3])):
        tangent[j, hh] = np.cross(axis / np.linalg.norm(axis), (xyz[hh] - xyz[c]) / BOHR)
    return mc, tangent.reshape(2, -1)


def run(library):
    records = json.loads((BASE / 'cubic/results/ethylene.json').read_text())
    out = {}
    for tag in ('balanced', 'cubic'):
        if tag == 'cubic':
            q = np.array(records['offset_rad'])
            slopes = records['slopes']
        else:
            ctrl = json.loads((BASE / 'xms/intersections/ethylene_balanced.json').read_text())
            q = np.array(ctrl['offset'])
            slopes = ctrl['fits'][-1]['slopes']
        expected = next(v for v in records['samples'] if np.linalg.norm(q - v['q_rad']) < 1.0e-11)
        mc, tangent = reference(q)
        ref = sacasscf.prepare(mc)
        require(
            ref.info["orbital_gradient"] < 1.0e-11 and ref.info["ci_residual"] < 1.0e-11,
            "nonstationary reference",
        )
        print(tag, 'SA', mc.e_states, expected['energies_Eh']['casscf'], ref.info, flush=True)
        cas = state_check(np.asarray(mc.e_states), expected['energies_Eh']['casscf'])
        if tag == 'cubic':
            model = Cubic(ref.data, sparse_library=library, max_mib=6144)
            result = model.response(ref)
        else:
            model = pt.Surface(ref.data, order='balanced', s=100.0, eta=1.0e-6)
            result = adjoint.Adjoint.from_surface(ref, model).all()
        value = state_check(model.energies, expected['energies_Eh'][tag])
        require(
            np.isnan(result['nac'][0, 1]).all() and np.isnan(result['gradients'][:2]).all(),
            'unresolved simple-state definition',
        )
        a = result['numerator']
        jac = np.vstack([(a[0, 0] - a[1, 1]).ravel(), 2 * a[0, 1].ravel()])
        angular = np.linalg.svd(jac @ tangent.T, compute_uv=False)[::-1]
        print(tag, 'projected', angular, 'vs fits', slopes, 'delta', angular / slopes - 1, flush=True)
        require(np.max(abs(angular / slopes - 1)) < 1.0e-5, 'angular slope check')
        out[tag] = dict(
            q_rad=q,
            energies_Eh=model.energies,
            sa=cas,
            spectrum=value,
            diagnostics=result['info'],
            max_z_residual=max(r['residual'] for r in result['info']['solves']),
            gap_jacobian_Eh_per_bohr=jac,
            cartesian_slopes_Eh_per_bohr=np.linalg.svd(jac, compute_uv=False),
            tangent_bohr_per_rad=tangent,
            angular_slopes_Eh_per_rad=angular,
            relative_to_fit=angular / slopes - 1,
        )
    j = [r['gap_jacobian_Eh_per_bohr'].T for r in out.values()]
    out['angles_deg'] = np.rad2deg(subspace_angles(*j))
    print('lab-frame angles', out['angles_deg'])
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    results = run(args.library)
    with args.out.open('x') as f:
        print(json.dumps(results, allow_nan=False, indent=2, default=lambda x: x.tolist()), file=f)
