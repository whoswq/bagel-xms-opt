# SPDX-License-Identifier: GPL-3.0-or-later
"""Check method compatibility and recovery without requiring CUDA."""

from types import SimpleNamespace
import unittest

import numpy as np

from . import df
from ..nevpt2.invariant.csf import integrals


class TestSharedDF(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(502)
        self.g = df.DFFactors(rng.normal(size=(17, 4, 7)), 2, np, 0)
        self.args = (self.g, rng.normal(size=17), 2, 2, 3, 1.0)

    def test_legacy_exports(self):
        self.assertIs(integrals._Factors, df.DFFactors)
        self.assertIs(integrals._budget, df.workspace_bytes)
        self.assertIs(integrals._df_fock, df.fold_fock)
        self.assertIs(integrals.pair, df.closed_pair)
        np.testing.assert_array_equal(integrals.active(self.g, 2, 2), self.g.active())

    def test_retry_after_partial_sum(self):
        calls = []

        def multiply(left, right):
            calls.append(left.shape)
            if len(calls) == 2:
                raise MemoryError("second product failed")
            return left @ right

        profile = {}
        ref = df.closed_pair(*self.args, np, 1)
        out = df.closed_pair(*self.args, np, 4/1024, profile=profile, mm=multiply)
        self.assertEqual(profile["pair_retries"], 1)
        self.assertLess(profile["pair_width"]*2, calls[0][0])
        for x, y in zip(out, ref):
            np.testing.assert_allclose(x, y, rtol=1.e-13, atol=1.e-11)

    def test_compiler_fallback(self):
        class CompilationFailed(Exception):
            pass

        class MockDevice:
            cuda = SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (5120, 8192)),
                                   compiler=SimpleNamespace(CompileException=CompilationFailed))
            asnumpy = staticmethod(np.asarray)

            def __getattr__(self, name):
                return getattr(np, name)

            def RawKernel(self, source, name):
                self.loaded = name in source
                raise CompilationFailed("compiler unavailable")

        xp = MockDevice()
        self.assertEqual(df.workspace_bytes(xp, 1), 4096)
        profile = {}
        ref = df.closed_pair(*self.args, np, 1)
        with self.assertWarnsRegex(RuntimeWarning, "array reduction"):
            out = df.closed_pair(*self.args, xp, 1, profile=profile)
        self.assertTrue(xp.loaded)
        self.assertEqual(profile["pair_device"], "cuda_array")
        self.assertEqual(profile["pair_retries"], 1)
        for x, y in zip(out, ref):
            np.testing.assert_allclose(x, y, rtol=1.e-13, atol=1.e-11)
