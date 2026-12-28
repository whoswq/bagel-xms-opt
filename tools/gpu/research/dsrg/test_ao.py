# SPDX-License-Identifier: GPL-3.0-or-later
"""AO half transformations, symmetry checks and external tiling."""
import os
import unittest
from operator import matmul

import numpy as np

from .ao import AOFactors, _coulomb
from ._oracle import fixture
from .solver import solve
from ..common import df


class TestAO(unittest.TestCase):
    def test_stationary_triangle(self):
        # Irregular final panel, including exchange across panel boundaries.
        for p, a, v in ((1, 2, 5), (3, 2, 7), (4, 3, 11)):
            n = p+a+v
            rng = np.random.default_rng(278)
            factors = df.DFFactors(rng.normal(size=(n, p+a, 9)), p, np, 0)
            args = (factors, rng.normal(size=n), p, a, 3, 1., np, 128)
            expected = df.closed_pair(*args)
            profile = {}
            products = []
            def dot(x, y):
                products.append((x.shape, y.shape))
                return x @ y
            result = df.closed_pair(*args, mm=dot, panel_rows=2*p, profile=profile)
            self.assertEqual(profile["pair_tiles"], len(products))
            self.assertTrue(all(x[0] <= 2*p and y[1] <= 2*p for x, y in products))
            for x, y in zip(result, expected):
                np.testing.assert_allclose(x, y, atol=1.e-10, rtol=1.e-13)

    def _check(self, backend):
        # Both metric passes can have cancellation. The tiny charge shares
        # a warp lane with two large opposite terms in the first pass.
        xp = np if backend == "cpu" else __import__("cupy")
        w = np.zeros((7, 97))
        w[:, (0, 32, 64)] = [2.**15, 2.**-15, -(2.**15)]
        rho = np.ones((97, 2))
        rho[32] = [2.**-24, -2.**-23]
        result = _coulomb(xp, xp.asarray(w), xp.asarray(rho))
        expected = w.T @ np.tile(rho[32]*2.**-15, (7, 1))
        np.testing.assert_array_equal(result if xp is np else xp.asnumpy(result), expected)
        rng = np.random.default_rng(5)
        for dims in [(2, 2, 2, 2, 1), (1, 3, 4, 1), (0, 3, 2, 2)]:
            data = fixture(*dims)
            n = len(data["h1"])
            mo = np.linalg.qr(rng.normal(size=(n+1, n)))[0]
            w = np.linalg.qr(rng.normal(size=(9, 7)))[0].T
            raw = np.einsum("ip,jq,kpq,kr->ijr", mo, mo, data["df"], w, optimize=True)
            b = AOFactors(mo, raw, w)
            ref = solve(data, optimize=False)
            out = solve(dict(data, df=b), backend=backend)
            for k in ref["sectors"]:
                np.testing.assert_allclose(out["sectors"][k], ref["sectors"][k],
                                           atol=1.e-12, rtol=0., err_msg=k)
            args = (data["h1"], dims[0], dims[1], data["nfrozen"], np.eye(dims[1]))
            full = b.fold(*args, xp, 1 << 20, matmul)
            split = b.fold(*args, xp, 9500, matmul)
            for a, x in zip(full, split):
                self.assertLess(float(xp.max(xp.abs(a-x))), 1.e-12)
            with self.assertRaises(MemoryError):
                b.fold(*args, xp, 1, matmul)
            raw[0, 1, 0] += 0.001
            with self.assertRaises(ValueError):
                b.fold(*args, xp, 1 << 20, matmul)

    def test_rectangular(self):
        self._check("cpu")

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_rectangular_cuda(self):
        self._check("cuda")
