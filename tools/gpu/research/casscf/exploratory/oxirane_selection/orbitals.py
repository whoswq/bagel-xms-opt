"""Oxirane molecular-orbital diagnostics at the fixed geometry, independent of BAGEL timing."""
import json
from pathlib import Path
import sys
import numpy as np
import pyscf
from pyscf import scf, symm, lib, lo
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from frozen_energy import molecule


def compute():
    mol, aux = molecule(
        HERE / "sa3-cas67.json", HERE.parents[5] / "src/basis"
    )
    mol.symmetry = "C2v"
    mol.build(False, False)
    mf = scf.RHF(mol).density_fit(auxbasis=aux._basis)
    mf.conv_tol_grad = 1.0e-10
    mf.conv_tol = 1.0e-12
    mf.kernel()
    assert mf.converged and mol.nao == 230 and aux.nao == 496
    c = mf.mo_coeff
    nocc = mol.nelectron // 2
    labels = symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, c)
    s = mol.intor_symmetric("int1e_ovlp")
    r2 = mol.intor_symmetric("int1e_r2")
    x = lo.orth.orth_ao(mol, "meta_lowdin", s=s).T @ s @ c
    ox = [i for i, k in enumerate(mol.ao_labels()) if k.split()[1] == "O" and k.split()[2].startswith("2p")]
    rows = []
    for i in range(6, 23):
        rows.append(
            dict(
                mo=i + 1,
                irrep=str(labels[i]),
                energy=float(mf.mo_energy[i]),
                r2_bohr2=float(c[:, i] @ r2 @ c[:, i]),
                O_2p=float(sum(x[ox, i] ** 2)),
            )
        )
    # Singlet CIS in the complete singles basis, using the same fitted ERIs.
    nv = c.shape[1] - nocc
    ao = lib.unpack_tril(np.vstack(list(mf.with_df.loop())))
    b = np.einsum("Puv,ui,vj->Pij", ao, c, c, optimize=True)
    ov = b[:, :nocc, nocc:].reshape(len(b), -1)
    oo = b[:, :nocc, :nocc].reshape(len(b), -1)
    vv = b[:, nocc:, nocc:].reshape(len(b), -1)
    a = 2 * (ov.T @ ov)
    a -= (oo.T @ vv).reshape(nocc, nocc, nv, nv).transpose(0, 2, 1, 3).reshape(a.shape)
    a[np.diag_indices_from(a)] += (mf.mo_energy[None, nocc:] - mf.mo_energy[:nocc, None]).ravel()
    energies, vectors = eigh(a, subset_by_index=[0, 7])
    assert np.linalg.norm(a @ vectors - vectors * energies) < 1.0e-10
    transitions = []
    for i, energy in enumerate(energies):
        weights = vectors[:, i].reshape(nocc, nv) ** 2
        ids = np.unravel_index(np.argsort(weights.ravel())[::-1][:6], weights.shape)
        terms = [
            dict(occ=int(a + 1), vir=int(b + nocc + 1), weight=float(weights[a, b])) for a, b in zip(*ids)
        ]
        transitions.append(dict(root=i + 1, eV=float(energy * 27.211386245988), terms=terms))
    return dict(program="PySCF " + pyscf.__version__, rhf_Eh=mf.e_tot, orbitals=rows, tda=transitions)


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2))
