# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare the one-slot factorization against the original ordered CSF blocks."""
import os
import unittest

import numpy as np

from .csf import Block, Hamiltonian
from .csf_leg import Leg, _projection, leg_kind


class _Problem(Hamiltonian):
    def __init__(self, a, ne, closed, virtual):
        rng = np.random.default_rng(3577)
        n = closed+a+virtual
        h = rng.normal(size=(n, n))
        b = rng.normal(size=(4, n, n))
        self.graph, self.channels, self.terms = self._prepare(
            h+h.T, 0.1*(b+b.swapaxes(1, 2)), 1.7, closed, 0, a, ne)
        self.x = rng.normal(size=self.dim)
        self.initial = rng.normal(size=self.dim)
        self.diag = rng.normal(size=self.dim)

    def original(self, kind):
        selected = (("vv",), ("vv", "aa"), ("va", "av")) if kind == "p" else (
                    ("cc",), ("cc", "aa"), ("ac", "ca"))
        assert set(ops for ops in self.terms if leg_kind(ops) == kind) == set(selected)
        diag, out = self.diag.copy(), self.initial.copy()
        for src, dst, common, ops, g, s in self._operators(
                self.graph, self.channels, self.terms,
                skip=lambda sector, ops: ops not in selected):
            if ops:
                block = Block(src, dst, common)
                block.add(g, s, np, diag)
                block.apply(self.x, out)
        return out, diag

    def groups(self, kind):
        t = int(kind == "p")
        for sector, channels in self.channels.items():
            if sector[t]:
                for sign in sorted(set(ch.pairs[1-t].sign for ch in channels)):
                    # Reverse the ordering to catch reliance on exchange parity.
                    yield [c for c in reversed(channels) if c.pairs[1-t].sign == sign]


class TestLeg(unittest.TestCase):
    def check_actions(self, problem, xp=np):
        for kind in ("p", "h"):
            expected, diagonal = problem.original(kind)
            for sparse, dtype, split in ((False, np.float64, False), (True, np.float64, True),
                                         ("auto", np.float32, True), (True, np.float32, False)):
                with self.subTest(kind=kind, sparse=sparse, dtype=dtype, split=split):
                    x = xp.asarray(problem.x, dtype=dtype)
                    y = xp.array(problem.initial, dtype=dtype, copy=True)
                    diag = problem.diag.copy()
                    for group in problem.groups(kind):
                        args = problem.graph, group, kind, problem.terms, xp
                        op = Leg(*args, sparse=sparse, dtype=dtype)
                        if split:
                            op = Leg(*args, dtype=dtype, sparse=sparse,
                                     workspace_bytes=op.row_bytes)
                            self.assertEqual(op.tile, 1)
                        op.add_diag(diag)
                        op.apply(x, y)
                    result = y if xp is np else xp.asnumpy(y)
                    np.testing.assert_allclose(diag, diagonal, rtol=0., atol=1.e-12)
                    if dtype == np.float64:
                        np.testing.assert_allclose(result, expected, rtol=0., atol=1.e-12)
                    else:
                        self.assertLess(np.linalg.norm(result-expected),
                                        2.e-6*np.linalg.norm(expected))

    def test_ordered_blocks(self):
        self.check_actions(_Problem(3, 2, 2, 3))

    def test_boundaries(self):
        # Empty/full active spaces may still require lower paths. One
        # orbital removes the antisymmetric pair of external orbitals.
        for args in ((2, 0, 3, 2), (2, 4, 2, 3), (3, 4, 1, 1)):
            with self.subTest(args=args):
                self.check_actions(_Problem(*args))

    def test_auto(self):
        # Sparse selection changes storage only, even for very small entries.
        spin = np.eye(256)
        spin[5, 17] = 1.e-150
        left, right = _projection(spin, np, np.float64, "auto")
        np.testing.assert_array_equal(left.toarray(), spin)
        np.testing.assert_array_equal(right.toarray(), spin.T)
        for dense in (spin[:8], np.ones_like(spin)):
            left, right = _projection(dense, np, np.float64, "auto")
            np.testing.assert_array_equal(left, dense)
            self.assertIsNone(right)

    def test_guards(self):
        p = _Problem(2, 2, 2, 3)
        group = next(p.groups("p"))
        args = p.graph, group, "p", p.terms
        with self.assertRaises(MemoryError):
            Leg(*args, workspace_bytes=Leg(*args).row_bytes-1)
        with self.assertRaises(ValueError):
            Leg(*args, sparse="screen")
        with self.assertRaises(ValueError):
            Leg(p.graph, group*2, "p", p.terms)
        with self.assertRaises(ValueError):
            Leg(*args).apply(p.x, p.x.astype(np.float32))

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_column_leg(self):
        import cupy as cp
        p = _Problem(5, 4, 2, 27)
        group = next(g for g in p.groups("p") if g[0].sector == (2, 2))
        args = p.graph, group, "p", p.terms, cp
        opts = dict(dtype=np.float32, sparse=True, warp_panels=True)
        base = Leg(*args, **opts)
        # Force an uneven last tile, which uses the narrow batch path.
        fast = Leg(*args, workspace_bytes=5*base.row_bytes, fast_fp32=True, **opts)
        self.assertTrue(any(hasattr(right, "columns") for _, right, _ in fast.factors))
        self.assertEqual(fast.orbital_tile, 5)
        x = cp.asarray(p.x, dtype=cp.float32)
        y = cp.asarray(p.initial, dtype=cp.float32)
        ref = y.copy()
        base.apply(x, ref)
        fast.apply(x, y)
        self.assertLess(float(cp.linalg.norm(y-ref)), 2.e-6*float(cp.linalg.norm(ref)))

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_device(self):
        import cupy as cp
        self.check_actions(_Problem(3, 2, 2, 3), cp)


if __name__ == "__main__":
    unittest.main()
