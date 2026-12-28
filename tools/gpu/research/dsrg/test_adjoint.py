# SPDX-License-Identifier: GPL-3.0-or-later
"""Bilinear and nuclear checks of the complete reverse path."""
from importlib.util import find_spec
import os
import unittest

import numpy as np

from . import derivatives, response
from ._oracle import fixture
from .adjoint import Adjoint


class TestAdjoint(unittest.TestCase):
    def _check(self, xp):
        rng = np.random.default_rng(1229)
        for dims, s in (((1, 3, 4, 1), .5), ((2, 2, 2, 2, 1), .5),
                        ((0, 3, 2, 1), .5), ((1, 2, 2, 1), 0.)):
            d = fixture(*dims)
            h, b, c = (rng.normal(size=d[key].shape) for key in ("h1", "df", "ci"))
            t = dict(h1=h+h.T, df=b+b.swapaxes(1, 2), ci=c-d["ci"]@(c.T @ d["ci"]),
                     enuc=.123, connection=h-h.T)
            v = derivatives.direction(d, t, s=s)
            f = Adjoint(d, xp=xp, s=s)
            np.testing.assert_allclose(f.energy["heff"], v["vectors"] @ np.diag(v["energies"]) @
                                       v["vectors"].T, atol=5.e-12, rtol=0.)

            def dot(y):
                return float(sum(xp.vdot(xp.asarray(t[k]), z) for k, z in y.items()))

            for seed in (np.eye(2), np.array([[1., -.13], [-.13, -.7]])):
                dy = f.matrix(xp.asarray(seed), float(seed.trace()))
                self.assertAlmostEqual(dot(dy), np.sum(v["dheff"]*seed), delta=1.e-10)
                o = f.c+f.a
                cols = xp.zeros(dy["df"].shape[:2]+(o,))
                f.matrix(xp.asarray(seed), float(seed.trace()), df_out=cols)
                xp.testing.assert_allclose(cols, dy["df"][..., :o], atol=1.e-11, rtol=0.)
            left = v["vectors"]
            a, e = f.connections(xp.asarray(left @ np.array([[0., .5], [-.5, 0.]]) @ left.T))
            self.assertAlmostEqual(dot(a), v["connection"][0, 1], delta=1.e-11)
            self.assertAlmostEqual(dot(e), v["external_correction"][0, 1], delta=1.e-11)

    def test_transpose(self):
        self._check(np)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_cuda_transpose(self):
        import cupy as cp
        self._check(cp)


@unittest.skipUnless(find_spec("pyscf"), "molecular reference requires PySCF")
class TestNuclear(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyscf import gto
        mol = gto.M(atom="O 0 0 0; H 0.85 0.12 0.48; H -0.74 0.10 0.55",
                    basis="cc-pvdz", unit="Angstrom", verbose=0)
        cls.pt = response.reference(mol, 2, 2, 2, nfrozen=1)
        cls.cpu = response.prepare(cls.pt)
        cls.expected = derivatives.cartesian(cls.cpu, method="forward")

    def _compare(self, ref, device):
        for key in ("energies", "gradients", "numerator", "nac", "external_correction", "nac_pt1"):
            np.testing.assert_allclose(device[key], ref[key], atol=1.e-10, rtol=0., err_msg=key)
        self.assertEqual(device["info"]["rhs"], 4)
        self.assertLess(device["info"]["worst_cp_residual"], 1.e-10)

    def test_nuclear(self):
        self._compare(self.expected, derivatives.cartesian(self.cpu))
        with self.assertRaises(ValueError):
            derivatives.cartesian(self.cpu, method="numeric")

    def test_translational_identity(self):
        # The production contraction never constructs the auxiliary-center leg.
        from pyscf import df
        aux = df.incore.aux_e2(self.pt.mol, self.pt.aux, intor="int3c2e_ip2",
                               comp=3, aosym="s1").transpose(3, 1, 2, 0)
        x = self.cpu.integrals.ip_ao
        np.testing.assert_allclose(aux, -(x + x.swapaxes(1, 2)), atol=2.e-11, rtol=0.)

    def test_from_orbitals(self):
        p = self.pt
        ref = response.from_orbitals(p.mol, p.mo, p.data, auxbasis="cc-pvdz-jkfit")
        self._compare(self.expected, derivatives.cartesian(response.prepare(ref)))
        with self.assertRaises(ValueError):
            response.from_orbitals(p.mol, p.mo*1.1, p.data, auxbasis="cc-pvdz-jkfit")
        with self.assertRaises(ValueError):
            response.prepare(ref, integral_backend="cuda")

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1" and
                         find_spec("gpu4pyscf"), "requires GPU4PySCF")
    def test_cuda_integrals(self):
        import cupy as xp
        p = self.pt
        ref = response.from_orbitals(p.mol, p.mo, p.data, auxbasis="cc-pvdz-jkfit",
                                      backend="cuda")
        self.assertIsInstance(ref.data["df"], xp.ndarray)
        for limit in (64, 6):
            cp = response.prepare(ref, backend="cuda", max_mib=limit, integral_backend="cuda")
            self.assertIs(cp.b, ref.data["df"])
            self.assertEqual(cp.info["integral_backend"], "cuda")
            self.assertIsNone(cp.info["integral_fallback"])
            for name in ("core", "enuc", "ip_s", "ip_j"):
                np.testing.assert_allclose(xp.asnumpy(getattr(cp.integrals, name)),
                                           getattr(self.cpu.integrals, name),
                                           atol=2.e-11, rtol=0., err_msg=name)
            for sl, block in cp.integrals.panels():
                idx = sl if isinstance(sl, slice) else xp.asnumpy(sl)
                np.testing.assert_allclose(xp.asnumpy(block), self.cpu.integrals.ip_ao[idx],
                                           atol=2.e-11, rtol=0.)
            self._compare(self.expected, derivatives.cartesian(cp, max_mib=limit))
            self.assertEqual(cp.info["df_seed_columns"], len(cp.h)*cp.o+1)
            self.assertEqual(cp.info["stream_h2d_bytes"], 0)
            self.assertEqual(cp.info["regenerated_panels"] > 0, limit == 6)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_cuda_nuclear(self):
        for limit in (64, 6):
            cp = response.prepare(self.pt, backend="cuda", max_mib=limit)
            actual = derivatives.cartesian(cp, max_mib=limit)
            self.assertEqual(actual["backend"], "cuda")
            self._compare(self.expected, actual)
            self.assertEqual(actual["info"]["stream_h2d_bytes"] == 0,
                             limit == 64 or cp.info["integral_backend"] == "cuda")
            self.assertEqual(actual["info"]["seed_h2d_bytes"], 0)
            self.assertEqual(actual["info"]["df_derivatives_resident"], limit == 64)


if __name__ == "__main__":
    unittest.main()
