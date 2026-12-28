# SPDX-License-Identifier: GPL-3.0-or-later
"""Import a BAGEL direct-CSF AO export without another orbital or CI solve."""
from pathlib import Path
import json

import numpy as np

from ..mrci.reference import export_reference, transform_one
from ..nevpt2.invariant.csf import graph
from . import response

# BAGEL's geometry reader uses the CODATA 2014 radius (src/util/constants.h).
# PySCF can use a different CODATA revision. Supply positions in bohr explicitly.
_BOHR = 5.2917721067e-11 * 1.e10
_BASIS = Path(__file__).resolve().parents[4]/"src"/"basis"


def _basis(name, elements):
    """Keep the contractions and shell ordering of the project's basis files."""
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("expected a BAGEL basis name")
    table = json.loads((_BASIS/(name.lower()+".json")).read_text())
    out = {}
    for symbol in elements:
        shells = out[symbol] = []
        for shell in table[symbol]:
            l = "spdfghik".index(shell["angular"].lower())
            coeff = np.column_stack((shell["prim"], *shell["cont"]))
            shells.append([l, *coeff.tolist()])
    return out


def _molecule(blocks):
    from pyscf import gto
    model, hf, _, cas = blocks
    if (not model.get("spherical", True) or cas.get("nspin", 0)
            or hf.get("charge", 0) != cas.get("charge", 0)
            or any("basis" in x or "df_basis" in x for x in model["geometry"])):
        raise ValueError("expected a spherical singlet with a common orbital and auxiliary basis")
    unit = _BOHR if model.get("angstrom", False) else 1.
    atoms = [(x["atom"].capitalize(), np.asarray(x["xyz"], dtype=float)/unit)
             for x in model["geometry"]]
    elements = {atom for atom, xyz in atoms}
    basis, auxbasis = (_basis(model[key], elements) for key in ("basis", "df_basis"))
    mol = gto.M(atom=atoms, unit="Bohr", charge=hf.get("charge", 0), basis=basis,
                cart=False, spin=0, symmetry=False, verbose=0)
    return mol, auxbasis


def _order(mol):
    """BAGEL row for each PySCF real spherical AO, without changing phases.

    Both use p_x, p_y, p_z. For l >= 2, src/integral/_carsph_*0.cc
    orders the real harmonics +l,-l,...,+1,-1,0. Libcint uses -l,...,+l.
    """
    order = []
    for shell in range(mol.nbas):
        l = mol.bas_angular(shell)
        offset = (list(range(2*l+1)) if l < 2 else
                  [*range(1, 2*l, 2), *range(2*l, -1, -2)])
        for _ in range(mol.bas_nctr(shell)):
            start = len(order)
            order.extend(start+i for i in offset)
    return np.asarray(order)


def _check_df(mol, aux, raw, idx):
    """Optional independent validation in bounded AO shell panels."""
    from pyscf import df
    j = _order(aux)
    loc = mol.ao_loc_nr()
    width = max(1, (16 << 20)//(8*mol.nao*aux.nao))
    first, largest = 0, 0.
    while first < mol.nbas:
        end = max(first+1, np.searchsorted(loc, loc[first]+width, side="right")-1)
        ref = df.incore.aux_e2(mol, aux, aosym="s1", shls_slice=(first, end, 0, mol.nbas, 0, aux.nbas))
        slab = raw[np.ix_(idx[loc[first]:loc[end]], idx, j)]
        err = np.max(np.abs(ref-slab))
        if not err < 1.e-8:
            raise ValueError(f"inconsistent three-center AO integrals ({err})")
        largest = max(largest, float(err))
        first = end
    return largest


def _check_paths(paths, nact, nelec):
    """Compare PathSet<16> labels to the actual active GUGA generator rows."""
    space = graph.Space(nact, nelec)
    labels = np.zeros(len(space), dtype=np.uint64)
    for i in range(nact):
        occ = graph.generator(space, space, i, i).diagonal()
        labels[occ == 1] |= np.uint64(1 << i)
        labels[occ == 2] |= np.uint64(1 << (16+i))
    # Same spatial occupations are consecutive in graph.Space. Bits 32+
    # are the zero-based spin-path index within each such block.
    row = np.arange(len(labels), dtype=np.uint64)
    starts = np.r_[True, labels[1:] != labels[:-1]]
    labels |= (row-np.maximum.accumulate(row*starts)) << 32
    if not np.array_equal(labels, paths):
        raise ValueError("CSF paths differ from the GUGA row order")


def orbitals(path, blocks, frozen, *, check_df=False):
    """Return molecule, reordered MOs, unmodified CSFs and energies, auxiliary basis, checks.

    path is the direct-CSF driver's data.bin and blocks is the list from the
    same input.json. No raw AO array is retained on return.
    """
    from pyscf import df, scf
    path = Path(path)
    data = export_reference(path, blocks, frozen, orbitals_only=True)
    if check_df and data['raw'] is None:
        raise ValueError("check_df requires a complete raw AO export")
    _check_paths(data['paths'], data['nact'], data['nelec_active'])
    mol, auxbasis = _molecule(blocks)
    aux = df.addons.make_auxmol(mol, auxbasis)
    n, m = data['mo'].shape
    if m != n or n != mol.nao or aux.nao != data['naux']:
        raise ValueError("inconsistent BAGEL/PySCF orbital or auxiliary dimensions")
    idx = _order(mol)
    mo = data['mo'][idx]
    # export_reference already checked dimensions, file size, CI and MOs.
    # Additionally compare the original AO operators in the converted basis.
    overlap = mol.intor_symmetric("int1e_ovlp")
    hcore = scf.hf.get_hcore(mol)
    pair = np.ix_(idx, idx)
    checks = dict(nuclear_abs=abs(mol.energy_nuc()-data["enuc"]),
                  overlap_max=np.max(abs(overlap-data["overlap"][pair])),
                  mo_orthogonality=np.linalg.norm(mo.T @ overlap @ mo-np.eye(n)),
                  hcore_ao_max=np.max(abs(hcore-data["hcore"][pair])),
                  hcore_mo_max=np.max(abs(transform_one(hcore, mo)-data["h1"])))
    for name, err in checks.items():
        if not err < 1.e-8:
            raise ValueError(f"inconsistent BAGEL/PySCF {name} ({err})")
    if check_df:
        checks['df_ao_max'] = _check_df(mol, aux, data["raw"], idx)
    fields = ('nclosed', 'nfrozen', 'nact', 'nelec_active', 'ci', 'e_cas')
    return mol, mo, {k: data[k] for k in fields}, auxbasis, checks


def reference(path, blocks, frozen, *, max_mib=2048, backend="cpu", check_df=False):
    """Make a response.Reference in the differentiable DF gauge, keeping the CAS columns."""
    mol, mo, data, auxbasis, _ = orbitals(path, blocks, frozen, check_df=check_df)
    return response.from_orbitals(mol, mo, data, auxbasis=auxbasis, max_mib=max_mib, backend=backend)
