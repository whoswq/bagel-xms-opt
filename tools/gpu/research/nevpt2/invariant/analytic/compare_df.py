"""Matched LiH DF comparison, including auxiliary-center and metric responses."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pyscf import gto, scf, mcscf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytic import pt, sa_refs, sacasscf, exterior
from scalar import krylov
from verify import require, state_check


def reference(r):
    mol = gto.M(atom=[('Li', (0, 0, 0)), ('H', (0, 0, r))], basis='cc-pvdz', unit='Bohr', verbose=0)
    aux = 'def2-universal-jkfit'
    mf = scf.RHF(mol).density_fit(auxbasis=aux).run(conv_tol=1.0e-12)
    require(mf.converged, 'RHF')
    mc = mcscf.CASSCF(mf, 2, 2).density_fit(auxbasis=aux)
    mc.fcisolver = sa_refs._ExactSinglet(mol)
    mc.state_average_([0.5, 0.5])
    mc.conv_tol, mc.conv_tol_grad = 1.0e-12, 1.0e-7
    mc.kernel()
    return sa_refs.refine(mc)


def inputs(path):
    with np.load(path / 'input.npz') as archive:
        data = dict(archive)
    e = data.pop('cas_energies')
    return data, e


def link(a, b, overlap):
    ov = exterior.overlap(a, b, a.rot.T @ overlap @ b.rot)
    require(min(abs(ov.diagonal())) > 0.99, 'lost state')
    return ov * np.sign(ov.diagonal())


def differences(center, pairs):
    out = []
    for step, (x, y) in zip((0.001, 0.0005), pairs):
        dx = (x[0].energies - y[0].energies) / (2 * step)
        ds = (link(center, *x) - link(center, *y)) / (2 * step)
        out.append(dict(step=step, H_z=dx.tolist(), d01_H_z=float((ds[0, 1] - ds[1, 0]) / 2)))
    return out


def solve(work):
    xms = json.loads((ROOT / 'xms/current/results/derivatives.json').read_text())
    x = xms['analytical']
    d0, energy = inputs(work / 'cases/lih')
    r0 = 3.0 / float(d0['enuc'])
    mc = reference(r0)
    ref = sacasscf.prepare(mc)
    initial = state_check(np.asarray(mc.e_states), energy)
    points = []
    for step in (1000, 500):
        branches = []
        for sign, tag in [(1, 'plus'), (-1, 'minus')]:
            file = work / 'diff' / (tag + str(step))
            z = reference(r0 + sign * step * 1.0e-6)
            data, _ = inputs(file)
            cross = mc.mo_coeff.T @ gto.intor_cross('int1e_ovlp', mc.mol, z.mol) @ z.mo_coeff
            branches.append(((sacasscf.prepare(z).data, cross), (data, np.load(file / 'mo_overlap.npy'))))
        points.append(branches)
    result = dict(
        bohr=r0,
        SA_reference=initial,
        SA_PySCF_Eh=list(mc.e_states),
        SA_BAGEL_Eh=energy.tolist(),
        auxiliary_MOs=mc.with_df.auxmol.nao_nr(),
        XMS={k: x[k] for k in ('energies_Eh', 'gradient_Eh_per_bohr', 'd01_per_bohr')},
        derivatives=ref.info,
        methods={},
    )
    for order in (0, 3, 'balanced'):

        def surface(d):
            return pt.Surface(d, order=order, eta=1.0e-6)

        w, bag = surface(ref.data), surface(d0)
        dirs = [w.direction(**ref.direction(v)) for v in np.eye(6).reshape(-1, 2, 3)]
        grad = np.array([q['gradients'] for q in dirs]).T.reshape(2, 2, 3)
        nac = np.array([q['nac'][0, 1] for q in dirs]).reshape(2, 3)
        trials = []
        for col in (0, 1):
            c = [w, bag][col]
            pairs = [[(surface(u[col][0]), u[col][1]) for u in pair] for pair in points]
            trials.append(differences(c, pairs))
        f1, f2 = trials[0]
        slope = (4 * np.asarray(f2['H_z']) - f1['H_z']) / 3
        coupling = (4 * f2['d01_H_z'] - f1['d01_H_z']) / 3
        de = float(np.max(abs(grad[:, 1, 2] - slope)))
        dn = float(abs(nac[1, 2] - coupling))
        require(de < 1.0e-8 and dn < 1.0e-8, 'DF analytic response')
        if order:
            k = krylov.solve(**d0, order=order, eta=1.0e-6, backend='moments')
            state_check(k['energies'], bag.energies)
        result['methods'][order] = dict(
            energies_Eh=w.energies.tolist(),
            archive_Eh=bag.energies.tolist(),
            reference_difference_Eh=(w.energies - bag.energies).tolist(),
            gradient_Eh_per_bohr=grad.tolist(),
            d01_per_bohr=nac.tolist(),
            d01_MO_and_graph_H_z=float(dirs[-1]['connection'][0, 1]),
            H_z_gradient_difference_xms=(
                grad[:, 1, 2] - np.asarray(x['gradient_Eh_per_bohr'])[:, 1, 2]
            ).tolist(),
            abs_d01_H_z_minus_abs_xms=float(abs(nac[1, 2]) - abs(x['d01_per_bohr'][1][2])),
            fd_pyscf=trials[0],
            fd_bagel=trials[1],
            richardson_gradient_error=de,
            richardson_coupling_error=dn,
        )
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='current XMS work tree with cases/ and diff/')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    text = json.dumps(solve(args.work), indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as stream:
            print(text, file=stream)
    else:
        print(text)
