# SPDX-License-Identifier: GPL-3.0-or-later
"""Small-molecule checks for the real equal-weight singlet CP equations."""
from dataclasses import replace
from importlib.util import find_spec
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy import linalg

from . import response
from .derivatives import direction
from .solver import solve


def _aligned_pair(center, other, vectors):
    """Cross-geometry MO and model alignment for two electrons in two sites.

    The independent CI rotation uses normalized symmetric spatial pairs,
    without invoking the GUGA implementation or its derivatives.
    """
    from pyscf import gto

    f, p = center.data["nfrozen"], center.data["nclosed"]
    o = p+2
    s = center.mo.T @ gto.intor_cross("int1e_ovlp", center.mol, other.mol) @ other.mo
    u = np.eye(len(s))
    for begin, end in zip((0, f, p, o), (f, p, o, len(s))):
        if end > begin:
            sl = slice(begin, end)
            u[sl, sl] = linalg.polar(s[sl, sl].T)[0]
    a = u[p:o, p:o]
    pairs = np.array([[[1., 0.], [0., 0.]], [[0., 0.], [0., 1.]], [[0., 1.], [1., 0.]]])
    pairs[2] /= np.sqrt(2.)
    w = np.einsum("ipq,pr,qs,jrs->ij", pairs, a, a, pairs)
    c = w.T @ other.data["ci"]
    c = c @ linalg.polar(c.T @ center.data["ci"])[0]
    # Direct model overlap with the closed-shell spectators eliminated by
    # the Schur complement. Keep state mixing and align only the signs.
    core = s[:p, :p]
    active = s[p:o, p:o] - s[p:o, :p] @ np.linalg.solve(core, s[:p, p:o])
    metric = np.einsum("ipq,pr,qs,jrs->ij", pairs, active, active, pairs)*np.linalg.det(core)**2
    side = solve(other.data)
    overlap = (center.data["ci"] @ vectors).T @ metric @ other.data["ci"] @ side["vectors"]
    return dict(h1=u.T @ other.data["h1"] @ u, df=u.T @ other.data["df"] @ u,
                ci=c, enuc=other.data["enuc"], connection=s @ u,
                gradients=side["energies"], nac=overlap*np.sign(np.diag(overlap)))


@unittest.skipUnless(find_spec("pyscf"), "molecular response tests require PySCF")
class TestResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyscf import gto
        cls.mol = gto.M(atom="O 0 0 0; H 0.85 0.12 0.48; H -0.74 0.10 0.55",
                        basis="cc-pvdz", unit="Angstrom", verbose=0)
        cls.point = response.reference(cls.mol, 2, 2, 2, nfrozen=1)
        cls.cp = response.prepare(cls.point)
        v = np.random.default_rng(42).normal(size=(cls.mol.natm, 3))
        cls.direction = v/np.linalg.norm(v)

    def test_cartesian_five_point(self):
        # Both the auxiliary basis and the frozen/inactive partition move.
        v = self.direction
        exact = self.cp.direction(v)
        self.assertGreater(np.linalg.norm(exact["connection"][0, 1:4]), 1.e-3)
        self.assertGreater(np.linalg.norm(exact["ci"]), 1.e-3)
        self.assertLess(self.cp.info["last_solve_residual"], 1.e-10)
        self.assertLess(self.cp.info["orbital_gradient"], 1.e-8)
        np.testing.assert_allclose(exact["connection"].T, -exact["connection"], atol=1.e-12)
        np.testing.assert_allclose(self.point.data["ci"].T @ exact["ci"], 0., atol=1.e-12)
        result = direction(self.point.data, exact)
        exact.update(gradients=result["gradients"], nac=result["nac"])
        h = .002
        numerical = {key: 0. for key in exact}
        for scale, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
            mol = self.mol.set_geom_(self.mol.atom_coords()+scale*h*v, unit="Bohr", inplace=False)
            side = response.reference(mol, 2, 2, 2, nfrozen=1, seed=self.point)
            for key, val in _aligned_pair(self.point, side, result["vectors"]).items():
                numerical[key] += (weight/(12*h))*val
        for key in exact:
            with self.subTest(tangent=key):
                np.testing.assert_allclose(exact[key], numerical[key], rtol=0., atol=5.e-7)

    def test_root_covariance_and_linearity(self):
        u, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(2, 2)))
        d = self.point.data
        rotated = replace(self.point, data=dict(d, ci=d["ci"] @ u))
        ref = self.cp.direction(self.direction)
        actual = response.prepare(rotated).direction(-2*self.direction)
        for key in ref:
            with self.subTest(tangent=key):
                value = ref[key] @ u if key == "ci" else ref[key]
                np.testing.assert_allclose(actual[key], -2*value, atol=2.e-10, rtol=0.)
        self.assertEqual(self.cp.natm, self.mol.natm)

    def _seeds(self):
        rng = np.random.default_rng(45)
        return {k: rng.normal(size=(2, 2)+np.shape(t)) for k, t in self.cp.direction(self.direction).items()}

    def test_batched_pullback(self):
        seeds = self._seeds()
        original = {k: x.copy() for k, x in seeds.items()}
        count = self.cp.info["solves"]
        result = self.cp.pullback(seeds)
        self.assertEqual(self.cp.info["solves"]-count, 1)
        self.assertEqual(result.shape, (2, 2, self.cp.natm, 3))
        for key in seeds:
            np.testing.assert_array_equal(seeds[key], original[key])
        for v in np.eye(3*self.cp.natm).reshape(-1, self.cp.natm, 3):
            forward = self.cp.direction(v)
            expected = sum(x.reshape(4, -1) @ np.ravel(forward[k]) for k, x in seeds.items())
            np.testing.assert_allclose(result.reshape(4, -1) @ v.ravel(), expected,
                                       atol=1.e-10, rtol=1.e-12)
        small = response.prepare(self.point, max_mib=10)
        np.testing.assert_allclose(small.pullback(seeds), result, atol=1.e-10, rtol=0.)
        self.assertGreater(small.info["last_rhs_batches"], 1)
        np.testing.assert_allclose(self.cp.pullback(dict(enuc=2.)), self.cp.integrals.enuc*2.)

    def _check_consumed(self, device, seeds):
        symmetric = {key: .5*(x+x.swapaxes(-1, -2)) if key in ('h1', 'df') else x
                     for key, x in seeds.items()}
        expected = self.cp.pullback(symmetric)
        xp = device.xp
        panel = {key: xp.array(x) for key, x in symmetric.items()}
        result = device.pullback(panel, symmetric=True, overwrite=True)
        if xp is not np:
            result = xp.asnumpy(result)
        np.testing.assert_allclose(result, expected, atol=2.e-9, rtol=0.)

    def test_consume_symmetric_seeds(self):
        self._check_consumed(self.cp, self._seeds())

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_cuda_pullback(self):
        import cupy as cp
        seeds = self._seeds()
        expected = self.cp.pullback(seeds)
        actual = {k: cp.asarray(x) for k, x in seeds.items()}
        forward = self.cp.direction(self.direction)
        for cap, resident in ((64, True), (6, False)):
            with self.subTest(limit=cap):
                device = response.prepare(self.point, backend="cuda", max_mib=cap, integral_backend="cpu")
                self.assertEqual(device.backend, "cuda")
                self.assertIsInstance(device.device_data['df'], cp.ndarray)
                self.assertEqual(device.info['df_derivatives_resident'], resident)
                before = device.info["d2h_bytes"]
                answer = device.pullback(actual)
                self.assertEqual(device.info["d2h_bytes"]-before, 4*8)
                self.assertIsInstance(answer, cp.ndarray)
                np.testing.assert_allclose(cp.asnumpy(answer), expected, atol=2.e-9, rtol=0.)
                self.assertEqual(device.info["seed_h2d_bytes"], 0)
                self.assertEqual(device.info["stream_h2d_bytes"] == 0, resident)
                self._check_consumed(device, seeds)
                direct = device.direction(cp.asarray(self.direction))
                for k in forward:
                    np.testing.assert_allclose(cp.asnumpy(direct[k]), forward[k], atol=2.e-10, rtol=0.)

    def test_entire_model_and_larger_active_space(self):
        for a, ne, m, extra in ((2, 2, 3, 0), (3, 4, 2, 8), (3, 2, 3, 9), (4, 4, 3, 51)):
            with self.subTest(nact=a, electrons=ne, roots=m):
                pt = response.reference(self.mol, a, ne, m)
                cp = response.prepare(pt)
                self.assertEqual(cp.info["ci_variables"], extra)
                zero = solve(pt.data, s=0.)
                self.assertLess(zero["residual"], 1.e-9)
                np.testing.assert_allclose(zero["energies"], pt.data["e_cas"], rtol=0., atol=1.e-9)
                tangent = cp.direction(self.direction)
                self.assertLess(cp.info["last_solve_residual"], 1.e-10)
                np.testing.assert_allclose(pt.data["ci"].T @ tangent["ci"], 0., atol=1.e-11)
                seed = np.random.default_rng(a).normal(size=pt.data["ci"].shape)
                xyz = cp.pullback(dict(ci=seed))
                self.assertAlmostEqual(np.sum(xyz*self.direction), np.sum(seed*tangent["ci"]), places=10)
                if not extra:
                    np.testing.assert_allclose(tangent["ci"], 0., atol=1.e-12)

    def test_guards(self):
        for v in (np.ones((3,)), np.ones((3, 3))*1j, np.full((3, 3), np.nan)):
            with self.assertRaises(ValueError):
                self.cp.direction(v)
        with self.assertRaisesRegex(ValueError, "invalid number of singlet roots"):
            response.reference(self.mol, 2, 2, 4)
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            response.reference(self.mol, 2, 2, 2, mo=self.point.mo*1.1)
        with self.assertRaisesRegex(MemoryError, "working memory"):
            response.reference(self.mol, 2, 2, 2, max_mib=1)
        with self.assertRaisesRegex(MemoryError, "working memory"):
            response.prepare(replace(self.point, max_mib=1))
        for bad in ({}, dict(wrong=0.), dict(h1=np.eye(3)), dict(enuc=np.nan),
                    dict(enuc=1j), dict(ci=self.cp.c, enuc=np.zeros(2))):
            with self.assertRaises(ValueError):
                self.cp.pullback(bad)
        with patch.dict(sys.modules, {"cupy": None}):
            fallback = response.prepare(self.point, backend="auto")
            self.assertTrue(fallback.info["fallback"])
            self.assertEqual(fallback.backend, "cpu")
            with self.assertRaises(ImportError):
                response.prepare(self.point, backend="cuda")
        with self.assertRaises(ValueError):
            response.prepare(self.point, backend="unknown")


if __name__ == "__main__":
    unittest.main()
