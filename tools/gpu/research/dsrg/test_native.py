# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent AO ordering, geometry and CSF round trips for native imports."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import native, response
from ..mrci.reference import export_reference


def _bagel_order(mol):
    """Indices into libcint for successive BAGEL x,y,z and real harmonics."""
    offsets = [[0], [0, 1, 2], [4, 0, 3, 1, 2], [6, 0, 5, 1, 4, 2, 3]]
    indices = []
    for shell in range(mol.nbas):
        for _ in range(mol.bas_nctr(shell)):
            indices.extend((len(indices)+np.asarray(offsets[mol.bas_angular(shell)])).tolist())
    return np.array(indices)


def _export(point, dest, damage=None, *, short=False):
    from pyscf import df, scf
    mol, aux, d = point.mol, point.aux, point.data
    n, q = mol.nao, aux.nao
    idx, auxidx = _bagel_order(mol), _bagel_order(aux)
    pair = np.ix_(idx, idx)
    h = scf.hf.get_hcore(mol)[pair]
    s = mol.intor_symmetric('int1e_ovlp')[pair]
    raw = df.incore.aux_e2(mol, aux, aosym='s1')[np.ix_(idx, idx, auxidx)]
    if damage == 'h1':
        h[0, 0] += .01
    if damage == 'df':
        raw[0, 0, -1] += .01
    w = np.linalg.inv(point.chol)[:, auxidx]
    with dest.open('wb') as f:
        np.array([n, q, n, 4, 2, n-6, 2, 3, 2], dtype="=i8").tofile(f)
        arrays = [np.array([1., d['enuc']]), d['e_cas'], point.mo[idx], d['ci'], h, s]
        if not short:
            arrays.extend((w, raw.transpose(2, 1, 0)))
        for x in arrays:
            x.ravel(order="F").tofile(f)
        paths = np.array([1 << 16, 2 << 16, 3], dtype="=u8")
        if damage == "paths":
            paths = paths[::-1]
        paths.tofile(f)


@unittest.skipUnless(find_spec("pyscf"), "native reference checks require PySCF")
class NativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyscf import gto
        atoms = [('O', [0., 0., 0.]), ('H', [1.50, .24, .96]), ('H', [-1.45, .15, 1.05])]
        mol = gto.M(atom=atoms, unit="Bohr", basis="cc-pvdz", verbose=0)
        cls.pt = response.reference(mol, 2, 2, 2, nfrozen=1)
        cls.blocks = [dict(basis='cc-pvdz', df_basis='cc-pvdz-jkfit', angstrom=True,
                           geometry=[dict(atom=a, xyz=(np.asarray(x)*.52917721067).tolist())
                                     for a, x in atoms]),
                      dict(charge=0), dict(nact=2, nelec=2), dict(charge=0, nspin=0, nstate=2)]

    def test_reference(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.bin'
            _export(self.pt, path)
            mol, mo, fields, _, checks = native.orbitals(path, self.blocks, 1, check_df=True)
            self.assertLess(max(checks.values()), 1.e-10)
            np.testing.assert_allclose(mol.atom_coords(), self.pt.mol.atom_coords(), atol=1.e-14, rtol=0.)
            np.testing.assert_array_equal(mo, self.pt.mo)
            point = native.reference(path, self.blocks, 1)
        for key in ('ci', 'e_cas'):
            np.testing.assert_array_equal(fields[key], self.pt.data[key])
            np.testing.assert_array_equal(point.data[key], self.pt.data[key])
        self.assertIsNone(point.mc)
        self.assertEqual(point.data['nfrozen'], 1)
        cp = response.prepare(point)
        self.assertLess(cp.info['ci_residual'], 1.e-9)
        self.assertLess(cp.info['orbital_gradient'], 1.e-8)

    def test_mismatch(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.bin'
            for damage, msg in (('df', "three-center"), ('h1', "hcore_ao"), ('paths', "CSF paths")):
                _export(self.pt, path, damage)
                with self.assertRaisesRegex(ValueError, msg):
                    native.orbitals(path, self.blocks, 1, check_df=True)
            _export(self.pt, path)
            bad = deepcopy(self.blocks)
            bad[0]['angstrom'] = False
            with self.assertRaisesRegex(ValueError, "nuclear_abs"):
                native.orbitals(path, bad, 1)
            bad[0]['spherical'] = False
            with self.assertRaisesRegex(ValueError, "spherical"):
                native.orbitals(path, bad, 1)

    def test_orbitals_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.bin'
            _export(self.pt, path, short=True)
            for options in ({}, dict(raw_ao=True)):
                with self.assertRaisesRegex(ValueError, "length"):
                    export_reference(path, self.blocks, 1, **options)
            with self.assertRaisesRegex(ValueError, "raw AO"):
                native.reference(path, self.blocks, 1, check_df=True)
            short = native.reference(path, self.blocks, 1)
            with path.open("ab") as f:
                f.write(b"\0")
            with self.assertRaisesRegex(ValueError, "length"):
                native.orbitals(path, self.blocks, 1)
            _export(self.pt, path)
            full = native.reference(path, self.blocks, 1)
        for key in ('ci', 'e_cas', 'h1', 'df'):
            np.testing.assert_array_equal(short.data[key], full.data[key])

    def test_spin_path_order(self):
        # Two distinct spin couplings have the same four single occupations.
        masks = (3, 5, 6, 9, 10, 12)
        labels = [d << 16 for d in masks]
        labels.extend(s | (d << 16) for s in masks for d in (1, 2, 4, 8) if not d & s)
        labels.extend((15, 15 | (1 << 32)))
        paths = np.array(labels, dtype="=u8")
        native._check_paths(paths, 4, 4)
        paths[-2:] = paths[-2:][::-1]
        with self.assertRaisesRegex(ValueError, "CSF paths"):
            native._check_paths(paths, 4, 4)


if __name__ == "__main__":
    unittest.main()
