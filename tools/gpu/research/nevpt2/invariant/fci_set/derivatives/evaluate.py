"""Analytic derivatives and displaced-overlap controls along the last H z axis."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bagel_scan import STEPS, np, require, save, B2A
from experiment import check_spectrum
from prepare import fci
from analytic import pt, compare_df, sacasscf, exterior, sa_refs
from pyscf import gto, scf, mcscf


def fci_point(data):
    n, occ = len(data['h']), (2, 2)
    require(n in (19, 20) and tuple(data['nelec'] + data['nclosed']) == occ, 'four electrons')
    h, g, en = data['h'], data['eri'], float(data['enuc'])
    solver = fci.direct_spin0.FCISolver()
    solver.verbose = 0
    solver.conv_tol_residual = 1.0e-11
    e, ci = solver.kernel(
        h,
        g,
        n,
        occ,
        nroots=3,
        tol=1.0e-14,
        ecore=en,
        lindep=1.0e-24,
        max_cycle=250,
        max_space=64,
        pspace_size=0,
    )
    op = fci.direct_spin1.absorb_h1e(h, g, n, occ, 0.5)
    errs = [
        float(np.linalg.norm(fci.direct_spin1.contract_2e(op, x, n, occ) - (w - en) * x))
        for w, x in zip(e, ci)
    ]
    s2 = [float(fci.spin_op.spin_square0(c, n, occ)[0]) for c in ci]
    require(
        np.all(solver.converged)
        and max(errs) < 1.0e-10
        and max(map(abs, s2)) < 1.0e-10
        and min(np.diff(e)) > 1.0e-3,
        'FCI spin, isolation or convergence',
    )
    return ci[:2], dict(energies_Eh=e.tolist(), residuals_Eh=errs, spin_squared=s2)


def slater(left, right, mo):
    # PySCF CI strings correspond to ascending integer bit masks per spin.
    ij = np.array([(i, j) for j in range(1, len(mo)) for i in range(j)])
    minor = np.linalg.det(mo[ij[:, None, :, None], ij[None, :, None, :]])
    return np.array([[np.vdot(u, minor @ v @ minor.T) for v in right] for u in left])


def phase(link):
    require(np.min(abs(link.diagonal())) > 0.99, 'lost state across displacement')
    return (link * np.sign(link.diagonal())).tolist()


def graph_link(left, right, mo):
    return phase(exterior.overlap(left, right, left.rot.T @ mo @ right.rot))


def local(data, job):
    molecule = job['bagel'][0]
    atoms = [(x['atom'], np.array(x['xyz']) / B2A) for x in molecule['geometry']]
    if len(atoms) == 2:
        r = 3.0 / float(data['enuc'])
        mc = compare_df.reference(r)
    else:
        r = atoms[-1][1][2]
        mol = gto.M(atom=atoms, basis='cc-pvdz', unit='Bohr', verbose=0)
        mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit').run(conv_tol=1.0e-12)
        require(
            mf.converged and abs(mol.energy_nuc() - float(data['enuc'])) < 1.0e-11, 'geometry or HF'
        )
        mc = mcscf.CASSCF(mf, 2, 2).density_fit(auxbasis='cc-pvdz-jkfit')
        mc.fcisolver = sa_refs._ExactSinglet(mol)
        mc.state_average_([0.5, 0.5])
        mc.conv_tol, mc.conv_tol_grad = 1.0e-12, 1.0e-7
        mc.max_cycle_macro = 200
        mc.kernel()
        mc = sa_refs.refine(mc)
    ref = sacasscf.prepare(mc)
    w = pt.Surface(ref.data, order='balanced', s=100.0, eta=1.0e-6)
    bag = pt.Surface(data, order='balanced', s=100.0, eta=1.0e-6)
    ci, fx = fci_point(data)
    return (mc, ref, w, bag, ci), dict(
        bohr=r,
        fci=fx,
        pyscf_cas_Eh=list(mc.e_states),
        pyscf_balanced_Eh=w.energies.tolist(),
        bagel_balanced_Eh=bag.energies.tolist(),
        balanced_difference_Eh=check_spectrum([bag.energies, w.energies]),
        response=ref.info,
    )


def displacement(center, file, reference):
    with np.load(file / 'input.npz') as z:
        data = dict(z)
    cs, diagnostics = local(data, json.loads((file / 'reference.json').read_text()))
    mc, _, w, bag, ci = center
    z, _, wd, bd, cd = cs
    mo = np.load(file / 'mo_overlap.npy')
    cross = mc.mo_coeff.T @ gto.intor_cross('int1e_ovlp', mc.mol, z.mol) @ z.mo_coeff
    diagnostics.update(
        cas_difference_Eh=check_spectrum([diagnostics['pyscf_cas_Eh'], reference['cas_Eh']]),
        fci_link=phase(slater(ci, cd, mo)),
        bagel_link=graph_link(bag, bd, mo),
        pyscf_link=graph_link(w, wd, cross),
    )
    return diagnostics


def finite(plus, minus, step, method, xms_finite):
    def values(row):
        if method == 'fci':
            return row['fci']['energies_Eh'][:2]
        if method == 'xms':
            return row['xms']['energies_Eh']
        return row[method + '_balanced_Eh']

    de = np.subtract(values(plus), values(minus)) / (2 * step)
    if method == 'xms':
        nac = xms_finite
    else:
        ds = np.subtract(plus[method + '_link'], minus[method + '_link']) / (2 * step)
        nac = 0.5 * (ds[0, 1] - ds[1, 0])
    return np.r_[de, nac]


def compute(args):
    row, cases, diff = args
    key = row['key']
    folder = diff / key
    out = json.loads((folder / 'record.json').read_text())
    x = out['analytical']
    with np.load(cases / key / 'input.npz') as z:
        center, diag = local(dict(z), row['job'])
    out['central'] = diag
    diag.update(
        cas_difference_Eh=check_spectrum([row['reference']['cas_Eh'], diag['pyscf_cas_Eh']]),
        xms_check_Eh=check_spectrum([x['energies_Eh'], row['xms']['energies_Eh']]),
        balanced_check_Eh=check_spectrum([row['balanced']['energies_Eh'], diag['bagel_balanced_Eh']]),
        fci_check_Eh=check_spectrum([row['fci']['energies_Eh'], diag['fci']['energies_Eh'][:2]]),
    )
    _, ref, w, _, _ = center
    direction = np.zeros((center[0].mol.natm, 3))
    direction[-1, -1] = 1.0
    d = w.direction(**ref.direction(direction))
    xms = np.r_[np.asarray(x['gradients'])[:, -1, 2], x['d01'][-1][2]]
    balanced = np.r_[d['gradients'], d['nac'][0, 1]]
    diag.update(analytic_balanced=balanced.tolist(), analytic_xms=xms.tolist())
    for label, z in out['points'].items():
        z.update(displacement(center, folder / label, z['reference']))
    results = {}
    for method in ['fci', 'pyscf', 'bagel', 'xms']:
        trial = []
        for step, fd in zip(STEPS, out['finite_nac']):
            label = str(int(1.0e6 * step))
            a, b = [out['points'][tag + label] for tag in ['plus', 'minus']]
            nac = np.asarray(fd['d01'])
            if np.vdot(nac, x['d01']) < 0:
                nac = -nac
            require(
                abs(a['bohr'] - b['bohr'] - 2 * step) < 1.0e-12 and step == fd['step_bohr'], 'step size'
            )
            trial.append(finite(a, b, step, method, nac[-1, 2]))
        y, z = trial
        extrap = (4 * z - y) / 3
        results[method] = dict(
            large=y.tolist(),
            small=z.tolist(),
            richardson=extrap.tolist(),
            fine_correction=np.abs(extrap - z).tolist(),
        )
        if method != 'fci':
            refv = (xms if method == 'xms' else balanced).copy()
            # The PySCF/BAGEL orbital and CI phases need not be identical.
            if method == 'bagel' and np.sign(extrap[2]) != np.sign(refv[2]):
                refv[2] *= -1
            errors = extrap - refv
            results[method]['fd_minus_analytic'] = errors.tolist()
    out['finite'] = results
    out['errors'] = {}
    f = np.asarray(results['fci']['richardson'])
    for method, v in [('balanced', balanced), ('xms', xms)]:
        errors = v - f
        errors[2] = abs(v[2]) - abs(f[2])
        out['errors'][method] = errors.tolist()
    print(key, 'FCI', f, 'balanced', balanced, 'XMS', xms, flush=True)
    save(folder / 'detailed.json', out)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--raw', type=Path, default=Path(__file__).resolve().parents[1] / 'raw.json')
    p.add_argument('--diff', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--species', choices=('LiH', 'H4'), default='LiH')
    args = p.parse_args()
    rows = [x for x in json.loads(args.raw.read_text())['points'] if x['species'] == args.species]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        points = list(pool.map(compute, [(x, args.cases, args.diff) for x in rows]))
    save(args.out, dict(steps_bohr=STEPS, values=['dE0_Hz', 'dE1_Hz', 'd01_Hz'], points=points))
