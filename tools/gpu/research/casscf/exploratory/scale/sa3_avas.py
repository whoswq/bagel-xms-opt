"""Offline AVAS selection for the fixed planar RHF input. Never launches a CASSCF job."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf.mcscf import avas

from sa3_character import build, naphthalene, permutation, projections, require


def analyze(initial, final, export=None):
    mf = build(naphthalene()['bagel'][0])
    m = mf.mol
    s = mf.get_ovlp()
    perm = permutation(m)

    def read(p):
        c = np.fromfile(p, dtype='<f8').reshape(m.nao, m.nao, order='F')[perm]
        require(np.linalg.norm(c.T @ s @ c - np.eye(m.nao)) < 1.0e-7, 'Invalid orbital convention')
        return c

    c = read(initial)
    nocc = m.nelectron // 2
    mf.mo_coeff = c
    mf.mo_occ = np.r_[np.full(nocc, 2.0), np.zeros(m.nao - nocc)]
    # No canonicalization: the input contains MO vectors but no orbital energies.
    obj = avas.AVAS(mf, ['C 2pz'], minao='minao', threshold=0.2, canonicalize=False, verbose=0)
    n, ne, mo = obj.kernel()
    no = int(np.sum(obj.occ_weights > obj.threshold))
    nv = int(np.sum(obj.vir_weights > obj.threshold))
    require((n, ne, no, nv) == (10, 10, 5, 5), 'Unexpected projection ranks')
    require(np.linalg.norm(mo.T @ s @ mo - np.eye(m.nao)) < 1.0e-7, 'AVAS orthogonality')
    active = mo[:, nocc - no : nocc + nv]
    occ = active[:, :no]
    vir = active[:, no:]
    odd, compact = projections(m, active, s)
    occ_projection = np.sum((c[:, :nocc].T @ s @ occ) ** 2, axis=1)
    vir_projection = np.sum((c[:, nocc:].T @ s @ vir) ** 2, axis=1)
    idx = np.argsort(-vir_projection)[:5]
    require(np.linalg.norm(c[:, :nocc].T @ s @ vir) < 1.0e-7, 'Occupied/virtual mixing')
    require(np.min(np.linalg.eigvalsh(odd)) > 1 - 1.0e-8, 'Non-pi active space')

    def inside(mos):
        return (np.linalg.svd(mos[:, 29:39].T @ s @ active, compute_uv=False) ** 2).tolist()

    out = dict(
        pyscf=pyscf.__version__,
        target='all ten carbon 2pz orbitals, MINAO',
        threshold=obj.threshold,
        canonicalize=False,
        active_electrons=int(ne),
        active_orbitals=int(n),
        selected_occupied=no,
        selected_virtual=nv,
        occupied_projection_spectrum=np.sort(obj.occ_weights)[::-1][:6].tolist(),
        virtual_projection_spectrum=np.sort(obj.vir_weights)[::-1][:6].tolist(),
        odd_eigenvalues=np.linalg.eigvalsh(odd).tolist(),
        compact_pz_eigenvalues=np.linalg.eigvalsh(compact).tolist(),
        principal_cosines_sq_rhf_window=inside(c),
        principal_cosines_sq_optimized_window=inside(read(final)),
        occupied_weights_in_rhf={
            str(i + 1): float(occ_projection[i]) for i in np.where(occ_projection > 0.01)[0]
        },
        top_five_virtual_weights_in_rhf={str(nocc + i + 1): float(vir_projection[i]) for i in idx},
        best_unrotated_virtual_trace_fraction=float(vir_projection[idx].sum() / nv),
    )
    if export:
        # Raw diagnostic matrix. BAGEL AO order, column major, inactive/active/virtual.
        # This file is not a BAGEL reference archive.
        with export.open('xb') as stream:
            mo[np.argsort(perm)].astype('<f8').ravel(order='F').tofile(stream)
        require(np.array_equal(read(export), mo), 'MO export round trip failed')
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('initial', type=Path)
    p.add_argument('final', type=Path)
    p.add_argument('--export', type=Path)
    a = p.parse_args()
    print(json.dumps(analyze(a.initial, a.final, a.export), indent=2, allow_nan=False))
