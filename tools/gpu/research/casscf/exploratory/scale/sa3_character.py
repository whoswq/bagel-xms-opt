"""Analyze only the three SA3 states at a converged naphthalene GPU geometry and orbital set."""
from pathlib import Path
import json
import sys

import numpy as np
import pyscf
from pyscf import fci, gto, mcscf, scf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'oxirane_selection'))
from character import permutation
sys.path.insert(0, str(HERE.parent))
from diagnostics import read_log, require, portable


def naphthalene():
    return json.loads((HERE / 'inputs/naphthalene.json').read_text())


def build(spec):
    require(spec['angstrom'] is False, 'Expected bohr coordinates')
    atoms = [(a['atom'], a['xyz']) for a in spec['geometry']]
    require(all(xyz[2] == 0 for _, xyz in atoms), 'Expected molecule in the xy plane')

    def basis(name):
        shells = json.loads((HERE.parents[5] / 'src/basis' / (name + '.json')).read_text())
        return {
            el: [
                ['spdfghi'.index(s['angular']), *map(list, zip(s['prim'], *s['cont'], strict=True))]
                for s in shells[el]
            ]
            for el in ('C', 'H')
        }

    mol = gto.M(
        atom=atoms, unit='Bohr', basis=basis(spec['basis']), cart=False, verbose=0, max_memory=12000
    )
    require(mol.nao == 644 and mol.nelectron == 68, 'Unexpected naphthalene model')
    return scf.RHF(mol).density_fit(auxbasis=basis(spec['df_basis']))


def projections(mol, coeff, s):
    # Odd in z for a planar molecule. PySCF spherical shell order is x,y,z
    # for p, and m=-l,...,+l for l>=2. The z parity is (-1)^(l+abs(m)).
    odd = np.zeros(mol.nao, dtype=bool)
    for i, start in enumerate(mol.ao_loc[:-1]):
        l = mol.bas_angular(i)
        if l == 1:
            odd[start + 2] = True
        elif l >= 2:
            for m in range(-l, l + 1):
                odd[start + l + m] = (l + abs(m)) % 2 == 1
    require(np.max(np.abs(s[odd][:, ~odd])) < 1.0e-10, 'Wrong reflection convention')
    odd_projector = coeff[odd].T @ s[odd][:, odd] @ coeff[odd]
    # Compact p_z span: two most compact contracted p shells on each carbon.
    idx = []
    for atom, (i, j, _, _) in enumerate(mol.aoslice_by_atom()):
        if mol.atom_symbol(atom) != 'C':
            continue
        p = [b for b in range(i, j) if mol.bas_angular(b) == 1]
        p.sort(key=lambda b: min(mol.bas_exp(b)), reverse=True)
        idx.extend(mol.ao_loc[b] + 2 for b in p[:2])
    require(len(idx) == 20, 'Unexpected carbon p shells')
    a = s[idx] @ coeff
    compact = a.T @ np.linalg.solve(s[idx][:, idx], a)
    return odd_projector, compact


def space_diagnostic(mol, s, c, ci, initial):
    """Compare the actual RHF and optimized subspaces, allowing arbitrary internal rotations."""
    start = np.fromfile(initial, dtype='<f8').reshape(mol.nao, -1, order='F')[permutation(mol)]
    require(
        np.linalg.norm(start.T @ s @ start - np.eye(start.shape[1])) < 1.0e-7,
        'Invalid initial AO convention',
    )
    odd0, compact0 = projections(mol, start, s)
    odd, compact = projections(mol, c, s)
    active = slice(29, 39)
    rot = start.T @ s @ c
    initial_mos = {}
    for i in range(start.shape[1]):
        if i in range(29, 39) or compact0[i, i] > 0.1:
            initial_mos[str(i + 1)] = dict(
                odd=float(odd0[i, i]),
                compact_pz=float(compact0[i, i]),
                closed_weight=float(np.linalg.norm(rot[i, :29]) ** 2),
                active_weight=float(np.linalg.norm(rot[i, active]) ** 2),
            )

    # Count reflection-odd directions in the closed / active spaces by the
    # spectrum, since individual optimized columns need not retain any RHF labels.
    def spectrum(a):
        return np.linalg.eigvalsh(a).tolist()

    vals, v = np.linalg.eigh(odd[active, active])
    require(max(abs(vals - np.rint(vals))) < 1.0e-7, 'Active space not invariant under reflection')
    odd_v, even_v = v[:, vals > 0.5], v[:, vals < 0.5]
    dm = np.array([fci.direct_spin1.make_rdm1(x, 10, 10) for x in ci])

    def occupations(d):
        require(abs(np.trace(d) - 10) < 1.0e-8, 'Invalid electron count')
        return {tag: spectrum(b.T @ d @ b)[::-1] for tag, b in [('odd', odd_v), ('even', even_v)]}

    closed_eig, closed_rot = np.linalg.eigh(odd[:29, :29])
    require(np.count_nonzero(closed_eig > 0.5) == 1, 'Unexpected inactive parity')
    double = rot[:, :29] @ closed_rot[:, -1]
    return dict(
        rhf_mos=initial_mos,
        initial_closed_odd=spectrum(odd0[:29, :29]),
        initial_active_odd=spectrum(odd0[active, active]),
        final_closed_odd=closed_eig.tolist(),
        final_odd_closed_rhf_weights={
            str(k + 1): float(double[k] ** 2) for k in np.argsort(-(double**2))[:6]
        },
        final_active_odd_electrons_by_state=[float(np.trace(d @ odd[active, active])) for d in dm],
        occupations_by_state=[occupations(d) for d in dm],
        state_averaged_occupations=occupations(dm.mean(axis=0)),
    )


def analyze(folder, ref, initial=None):
    job, row = read_log(folder)
    _, original = read_log(ref)
    require(portable(job) == naphthalene(), 'Unexpected input')
    require(
        original['states_Eh'] == row['states_Eh'] and original['rhf_Eh'] == row['rhf_Eh'],
        'Snapshot and source energies differ',
    )
    mf = build(job['bagel'][0])
    mol = mf.mol
    path = folder / 'converged.bin'
    c = np.fromfile(path, dtype='<f8').reshape(mol.nao, -1, order='F')[permutation(mol)]
    s = mf.get_ovlp()
    orth = np.linalg.norm(c.T @ s @ c - np.eye(c.shape[1]))
    require(orth < 1.0e-7, 'Incompatible MO convention')
    active = c[:, 29:39]
    odd, compact = projections(mol, active, s)
    r = np.einsum('ui,xuv,vj->xij', active, mol.intor('int1e_r', comp=3), active, optimize=True)
    r2 = active.T @ mol.intor_symmetric('int1e_r2') @ active
    print(
        'Odd and compact projections',
        np.linalg.eigvalsh(odd),
        np.linalg.eigvalsh(compact),
        file=sys.stderr,
        flush=True,
    )

    # No orbital relaxation. Re-evaluate the three lowest singlets in that one CAS.
    cas = mcscf.CASCI(mf, 10, 10)
    cas.mo_coeff = c
    h, core = cas.get_h1eff()
    eri = cas.get_h2eff()
    solver = fci.direct_spin0.FCISolver()
    solver.conv_tol_residual = 1.0e-8
    solver.verbose = 0
    e, ci = solver.kernel(
        h, eri, 10, 10, ecore=core, nroots=3, tol=1.0e-15, max_cycle=250, max_space=65, lindep=1.0e-22
    )
    h2 = fci.direct_spin1.absorb_h1e(h, eri, 10, 10, 0.5)
    residual = [
        float(np.linalg.norm(fci.direct_spin1.contract_2e(h2, x, 10, 10) - (val - core) * x))
        for val, x in zip(e, ci)
    ]
    error = e - row['states_Eh']
    require(np.all(solver.converged) and max(residual) < 1.0e-8, f'CI residuals {residual}')

    def describe(v):
        mu = v @ r @ v
        return dict(
            odd_z=float(v @ odd @ v),
            compact_pz=float(v @ compact @ v),
            spread_bohr=float(np.sqrt(v @ r2 @ v - mu @ mu)),
        )

    states = []
    for i in (1, 2):
        d = fci.direct_spin1.trans_rdm1(ci[0], ci[i], 10, 10)
        dip = np.einsum('xij,ij->x', r, d)
        u, w, v = np.linalg.svd(d)
        states.append(
            dict(
                root=i,
                oscillator_strength=float(2 / 3 * (e[i] - e[0]) * (dip @ dip)),
                abs_transition_dipole_au=abs(dip).tolist(),
                pairs=[
                    dict(
                        fraction=float(w[k] ** 2 / (w @ w)), hole=describe(v[k]), particle=describe(u[:, k])
                    )
                    for k in range(len(w))
                    if w[k] ** 2 / (w @ w) > 0.01
                ],
            )
        )
    result = dict(
        pyscf_version=pyscf.__version__,
        states_Eh=row['states_Eh'],
        orthogonality_error=float(orth),
        odd_z_eigenvalues=np.linalg.eigvalsh(odd).tolist(),
        compact_pz_eigenvalues=np.linalg.eigvalsh(compact).tolist(),
        ci_difference_Eh=error.tolist(),
        ci_residual_norm=residual,
        ci_gaps_max_difference_Eh=float(np.ptp(error)),
        ci_energy_checks_pass=bool(max(abs(error)) <= 1.0e-10 and np.ptp(error) <= 1.0e-10),
        transitions=states,
    )
    if initial is not None:
        result['space'] = space_diagnostic(mol, s, c, ci, initial)
    return result


if __name__ == '__main__':
    print(json.dumps(analyze(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
