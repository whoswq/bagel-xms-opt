# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the pair-reduced ensemble density against ordered GUGA products."""
import os
import unittest

import numpy as np

from .density import _order, _panel_budget, densities, rotate
from ..nevpt2.invariant.csf.graph import Space


class TestDensities(unittest.TestCase):
    def test_panel_budget(self):
        # One row fits. Extra products must not consume that row's storage.
        k, m, group, peak = 64, 5, 3, 1301
        for room in (2*group*m*k, 400000, 5000000, 1 << 27):
            size, pieces = _panel_budget(room, group, peak, m, k)
            self.assertGreaterEqual(size, group*m*k)
            scratch = 0 if pieces == 1 else (pieces+1)*group*k*k
            self.assertLessEqual(2*size+scratch, room)
        self.assertGreater(pieces, 1)
        self.assertEqual(_panel_budget(1 << 26, 1, 117, m, k)[1], 1)

    def test_order(self):
        for a in range(1, 13):
            mid, pos, start, rank = _order(a)
            rev = np.arange(a*a).reshape(a, a).T.ravel()
            np.testing.assert_array_equal(np.sort(pos), np.arange(a*a))
            np.testing.assert_array_equal(rank, rank[rev])
            np.testing.assert_array_equal(pos[mid], start)
            self.assertTrue(np.all(pos >= start[rank]))

    def test_tile_cpu(self):
        self._check(np)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_tile_cuda(self):
        import cupy as cp
        self._check(cp)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_split_k_cuda(self):
        """The padded final CSF row must be zero, even for a short generator."""
        import cupy as cp
        n, m = len(Space(8, 8)), 5
        c = np.linalg.qr(np.random.default_rng(899).normal(size=(n, m)))[0]
        ref = densities(np, 8, 8, c, 1 << 28, False, optimize=True)
        for cap in (23 << 20, 1 << 28):
            got = densities(cp, 8, 8, cp.asarray(c), cap, False, optimize=True)
            np.testing.assert_allclose(cp.asnumpy(got[2]), ref[2], atol=3.e-13, rtol=0.)

    def _check(self, xp):
        rng = np.random.default_rng(3610)
        for a, ne, m in ((1, 0, 1), (2, 4, 1), (3, 2, 3), (5, 6, 4), (6, 6, 3)):
            with self.subTest(a=a, ne=ne):
                n = len(Space(a, ne))
                c = np.linalg.qr(rng.normal(size=(n, m)))[0]
                ref = densities(np, a, ne, c, 2**28, False)
                k = a*a
                live = 4*k*k*m*m + 5*k**3
                # Restrict the second pass to at most seven nonempty CSF rows.
                cap = 8*max(live + (2 if xp is np else 1)*n*m*k + 2*7*m*k, 2*n*m*k)
                r = np.linalg.qr(rng.normal(size=(a, a)))[0]
                for budget in (2**28, cap):
                    values = densities(xp, a, ne, xp.asarray(c), budget, False, optimize=True)
                    host = np.asarray if xp is np else xp.asnumpy
                    for rank, (x, y) in enumerate(zip(values[:3], ref[:3]), 1):
                        np.testing.assert_allclose(host(x), y, rtol=0., atol=3.e-13)
                        actual = rotate(xp, x, xp.asarray(r), rank)
                        target = rotate(np, y, r, rank, optimize=False)
                        np.testing.assert_allclose(host(actual), target, rtol=0., atol=3.e-13)
                    tr = np.einsum("pqrsuu->pqrs", host(values[2]))
                    g2 = np.trace(ref[1], axis1=-2, axis2=-1)/m
                    np.testing.assert_allclose(tr, (ne-2)*g2, rtol=0., atol=2.e-13)
                    if budget == 2**28:
                        previous = values[3]
                    else:
                        self.assertIsNot(previous, values[3])
                        self.assertIs(previous.op, values[3].op)

    def test_full_and_guards(self):
        c = np.eye(3)
        a = 2
        ref = densities(np, a, 2, c, 2**20, True)
        got = densities(np, a, 2, c, 2**20, True, optimize=True)
        for x, y in zip(got[:3], ref[:3]):
            np.testing.assert_array_equal(x, y)
        with self.assertRaises(MemoryError):
            densities(np, a, 2, c, 64, False, optimize=True)
        with self.assertRaises(ValueError):
            densities(np, a, 2, c[:2], 2**20, False, optimize=True)


if __name__ == "__main__":
    unittest.main()
