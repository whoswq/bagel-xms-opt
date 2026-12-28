# SPDX-License-Identifier: GPL-3.0-or-later
"""Check amplitude VJPs against fixed-frame JVPs and dense scalar derivatives."""
import os
import unittest

import numpy as np

from .adjoint import _small_transpose, _transpose
from .adjoint_blocks import AmplitudeAdjoint
from .codegen import program
from .derivatives import _pair_adjoint
from .solver import Blocks
from .tangent_blocks import amplitudes
from .test_tangent_blocks import case


class TestAdjoint(unittest.TestCase):
    def test_cpu(self):
        self._verify(np)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires CUDA")
    def test_cuda(self):
        import cupy as cp
        self._verify(cp)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires CUDA")
    def test_cuda_wick_transpose(self):
        """Test each generated kernel and GEMM fallback with unrestricted seeds."""
        import cupy as cp
        rng = np.random.default_rng(401)
        for a in (3, 6):
            sizes = dict(c=2, u=a, v=5)
            coeff = {r: rng.normal(size=(a,)*(2*r)) for r in range(4)}
            w = {k: cp.asarray(v) for k, v in coeff.items()}
            for sector, terms in program().items():
                if sector == "2h2p":
                    continue
                keys = {k for t in terms for k in (t.left, t.right)}
                src = {k: rng.normal(size=tuple(sizes[i] for i in k)) for k in keys}
                for left in (True, False):
                    ref = _transpose(np, coeff, src, terms, left)
                    for contiguous in (True, False):
                        arrays = {k: cp.asarray(x) if contiguous else
                                  cp.asarray(x[::-1].copy())[::-1] for k, x in src.items()}
                        direct = _small_transpose(cp, w, arrays, terms, left)
                        if a == 3 and contiguous:
                            self.assertIsNotNone(direct)
                        elif not contiguous or sector in ("1h0p", "0h1p"):
                            self.assertIsNone(direct)
                        result = _transpose(cp, w, arrays, terms, left)
                        self.assertEqual(ref.keys(), result.keys())
                        for k in result:
                            np.testing.assert_allclose(cp.asnumpy(result[k]), ref[k], rtol=0.,
                                                       atol=5.e-13, err_msg=sector+" "+k)

    def _verify(self, xp):
        host = np.asarray if xp is np else xp.asnumpy
        rng = np.random.default_rng(3381)
        args, _ = case()
        leg, dl, eps, f, df, g, dg, p, a, s = args
        for spacing in (None, 1.e-6, .009999, .010001, .25):
            if spacing is not None:
                eps[1] = eps[0]+spacing
                eps[-2] = eps[-3]+spacing
                np.fill_diagonal(f, eps)
            center = tuple(xp.asarray(v) for v in (leg, eps, f, g))
            blocks = Blocks(xp, center[0], center[2], center[1], p, a, center[3], s, fuse=True)
            adj = AmplitudeAdjoint(xp, *center, p, a, s, 4096, blocks=blocks)
            self.assertIs(adj.blocks, blocks)
            for label, terms in program().items():
                keys = sorted({k for t in terms for k in (t.left, t.right)})
                m, t = blocks.amplitudes(keys)
                _, _, dm, dt = amplitudes(*args, keys)
                bm, bt = ({k: rng.normal(size=m[k].shape) for k in keys} for _ in range(2))
                expected = sum((bm[k]*dm[k]+bt[k]*dt[k]).sum() for k in keys)
                seeds = [{k: xp.asarray(x) for k, x in table.items()} for table in (bm, bt)]
                adj.zero()
                adj.add(m, t, *seeds)
                value = sum((host(x)*y).sum() for x, y in zip(adj.result(), (dl, df, dg)))
                np.testing.assert_allclose(value, expected, rtol=0., atol=4.e-12, err_msg=label)
                for tag in keys:
                    np.testing.assert_array_equal(host(seeds[0][tag]), bm[tag])
                    np.testing.assert_array_equal(host(seeds[1][tag]), bt[tag])
            adj.zero()
            adj.closed_pair(0.)
            self.assertIsNone(adj._pair)
            b, c, v = _pair_adjoint(leg, eps, p, p+a, s)
            for weight in (1., -.3):
                cache = adj._pair
                adj.zero()
                adj.closed_pair(weight)
                if cache is not None:
                    self.assertIs(cache, adj._pair)
                self.assertLess(adj.pair_width, len(v))
                gb, gf, gg = map(host, adj.result())
                np.testing.assert_allclose(gb[p+a:, :p], weight*b, rtol=0., atol=2.e-13)
                np.testing.assert_allclose(gf[:p, :p], weight*c, rtol=0., atol=2.e-13)
                np.testing.assert_allclose(gf[p+a:, p+a:], weight*v, rtol=0., atol=2.e-13)
                self.assertFalse(np.any(gg))

    def test_guards(self):
        args, _ = case()
        leg, _, eps, f, _, gamma, _, p, a, s = args
        with self.assertRaises(MemoryError):
            AmplitudeAdjoint(np, leg, eps, f, gamma, p, a, s, 32)
        with self.assertRaises(MemoryError):
            AmplitudeAdjoint(np, leg, eps, f, gamma, p, a, s, 1024).closed_pair(1.)
        a0 = AmplitudeAdjoint(np, leg, eps, f, gamma, p, a, 0., 1024)
        a0.closed_pair(1.)
        self.assertFalse(any(np.any(x) for x in a0.result()))


if __name__ == "__main__":
    unittest.main()
