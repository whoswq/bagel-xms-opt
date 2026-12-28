# SPDX-License-Identifier: GPL-3.0-or-later
"""Numerical checks for narrow panels with odd dimensions and strided RHS."""
import os
import unittest

import numpy as np

from .panels import PanelProducts


class TestProducts(unittest.TestCase):
    def test_library(self):
        mm = PanelProducts(np)
        a = np.arange(125.).reshape(5, 25)
        x = np.arange(100.).reshape(25, 4)
        np.testing.assert_array_equal(mm(a, x), a @ x)
        self.assertFalse(mm.choices)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_gpu(self):
        import cupy as cp
        rng = np.random.default_rng(330)
        mm = PanelProducts(cp)
        a = cp.asarray(rng.normal(size=(517, 2053)))
        for t in (False, True):
            b = a.T if t else a
            for w in (2, 7, 16):
                x = cp.asarray(rng.normal(size=(len(b.T), w*2)))[:, ::2]
                ref = b @ x
                # Cover both operation orders independently of the tuning result.
                for parts in (1, 3):
                    out = mm._apply(a, x, t, parts)
                    cp.testing.assert_allclose(out, ref, atol=1.e-11, rtol=1.e-12)
                for _ in range(2):
                    cp.testing.assert_allclose(mm(b, x), ref, atol=1.e-11, rtol=1.e-12)
        self.assertEqual(len(mm.choices), 6)
        # Capacity or unsupported strides must fall back to library BLAS.
        x = cp.ones((a.shape[1], 3))
        cp.testing.assert_allclose(PanelProducts(cp, scratch=0)(a, x), a @ x)
