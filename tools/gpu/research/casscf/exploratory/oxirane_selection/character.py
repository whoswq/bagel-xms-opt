"""Fixed-orbital diagnostic. Reconstruct the BAGEL roots and compute singlet transition densities."""
import json
from pathlib import Path
import sys

import numpy as np
from pyscf import scf, fci, mcscf, symm
from orbitals import molecule, HERE

sys.path.insert(0, str(HERE.parent))
from diagnostics import read_log


def permutation(mol):
    order = np.arange(mol.nao)
    for k, start in enumerate(mol.ao_loc[:-1]):
        angular = mol.bas_angular(k)
        if angular in (2, 3):
            indices = [1, 3, 4, 2, 0] if angular == 2 else [1, 3, 5, 6, 4, 2, 0]
            order[start : start + 2 * angular + 1] = start + np.asarray(indices)
    return order


def transition(folder, mf, s, r1, r2):
    mol = mf.mol
    gpu = "-cpu-" not in folder.name
    job, log = read_log(folder, gpu=gpu)
    spec = job["bagel"][-1]
    nc, n, ns = (spec[k] for k in ("nclosed", "nact", "nstate"))
    ne = mol.nelectron - 2 * nc
    path = folder / "converged.bin"
    coeff = np.fromfile(path, dtype="<f8").reshape(mol.nao, -1, order="F")[permutation(mol)]
    orthogonal_error = np.linalg.norm(coeff.T @ s @ coeff - np.eye(coeff.shape[1]))
    if orthogonal_error > 1.0e-7:
        raise ValueError(f"Different AO convention {orthogonal_error}")
    cas = mcscf.CASCI(mf, n, ne)
    cas.mo_coeff = coeff
    h, core = cas.get_h1eff()
    eri = cas.get_h2eff()
    solver = fci.direct_spin0.FCISolver()
    solver.conv_tol_residual = 1.0e-8
    solver.verbose = 0
    energies, ci = solver.kernel(
        h, eri, n, ne, ecore=core, nroots=ns, tol=1.0e-15, max_cycle=250, max_space=65, lindep=1.0e-22
    )
    error = energies - log["states_Eh"]
    h2 = fci.direct_spin1.absorb_h1e(h, eri, n, ne, 0.5)
    residual = [
        float(np.linalg.norm(fci.direct_spin1.contract_2e(h2, c, n, ne) - (e - core) * c))
        for e, c in zip(energies, ci)
    ]
    if not np.all(solver.converged) or max(residual) > 1.0e-8 or max(abs(error)) > 1.0e-10:
        raise ValueError(f"Failed to recover roots {energies}, errors {error}, residuals {residual}")
    active = coeff[:, nc : nc + n]
    states = []

    def describe(orb):
        projection = (orb @ s @ mf.mo_coeff) ** 2
        ir = symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, orb[:, None], check=False)[0]
        moment = orb @ r1 @ orb
        extent = np.sqrt(orb @ r2 @ orb - moment @ moment)
        return dict(
            irrep=str(ir),
            spread_bohr=float(extent),
            rhf_weights={str(k + 1): float(projection[k]) for k in np.argsort(-projection)[:5]},
        )

    for root in range(1, ns):
        # PySCF stores D[p,q] = <0|a_q^+ a_p|i>, rows are particles.
        d = fci.direct_spin1.trans_rdm1(ci[0], ci[root], n, ne)
        dip = np.einsum("xij,ij->x", r1, active @ d @ active.T)
        u, w, v = np.linalg.svd(d)
        states.append(
            dict(
                root=root,
                strength=float(2 / 3 * (energies[root] - energies[0]) * (dip @ dip)),
                leading_fraction=float(w[0] ** 2 / (w @ w)),
                singular_values=w.tolist(),
                hole=describe(active @ v[0]),
                particle=describe(active @ u[:, 0]),
            )
        )
    return dict(
        states_Eh=log["states_Eh"],
        mo_orthogonality_error=float(orthogonal_error),
        ci_difference_Eh=error.tolist(),
        residual_norm=residual,
        transitions=states,
    )


def main(folders):
    mol, aux = molecule(
        HERE / "sa3-cas67.json", HERE.parents[5] / "src/basis"
    )
    mol.symmetry = "C2v"
    mol.build(False, False)
    mf = scf.RHF(mol).density_fit(auxbasis=aux._basis)
    mf.conv_tol_grad = 1.0e-10
    mf.conv_tol = 1.0e-12
    mf.kernel()
    assert mf.converged
    s = mf.get_ovlp()
    r1 = mol.intor("int1e_r", comp=3)
    r2 = mol.intor_symmetric("int1e_r2")
    out = {}
    for folder in folders:
        print(folder, file=sys.stderr, flush=True)
        out[str(folder)] = transition(folder, mf, s, r1, r2)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(list(map(Path, sys.argv[1:])))
