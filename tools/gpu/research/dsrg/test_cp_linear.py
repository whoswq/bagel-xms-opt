# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent block, rotation and fallback checks for the response factorization."""
import os
from types import SimpleNamespace
import unittest

import numpy as np

from . import cp_linear, response
from .cas_reference import SingletAverage
from .driver import for_json


class TestFactor(unittest.TestCase):
    def check_system(self, xp):
        rng = np.random.default_rng(9162)
        no, m, r = 5, 3, 8

        def matrix(values):
            x, _ = np.linalg.qr(rng.normal(size=(len(values),)*2))
            return (x*values) @ x.T

        a = matrix([1., -2., 3., 4., 5.])
        h = matrix(np.arange(r)+6.)
        e = matrix([.1, .1, .3])
        b = rng.normal(size=(no, m*r))*.08
        d = (2./m)*(np.kron(h, np.eye(m))-np.kron(np.eye(r), e.T))
        mat = np.block([[a, b], [b.T, d]])
        sv = np.linalg.svd(mat, compute_uv=False)
        rhs = rng.normal(size=(len(mat), 4))
        args = [xp.asarray(x) for x in (a, b, h, e)]
        work = SimpleNamespace(eliminate=True, dense_fits=True, info={})
        op = cp_linear.factor(xp, *args, work)
        self.assertEqual(work.info['factorization'], 'ci_schur')
        self.assertLessEqual(work.info['singular_lower_bound'], sv[-1])
        self.assertGreaterEqual(work.info['singular_upper_bound'], sv[0])
        for transpose in (False, True):
            x = op.solve(xp.asarray(rhs), transpose)
            y = op.action(x, transpose)
            if xp is not np:
                x, y = xp.asnumpy(x), xp.asnumpy(y)
            np.testing.assert_allclose(x, np.linalg.solve(mat.T if transpose else mat, rhs),
                                       atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(y, rhs, atol=1.e-12, rtol=0.)

    def test_schur(self):
        self.check_system(np)

    @unittest.skipUnless(os.environ.get('BAGEL_TEST_CUDA') == '1', 'requires CUDA')
    def test_cuda_schur(self):
        import cupy
        self.check_system(cupy)

    def test_unsafe_elimination(self):
        # The Sylvester block is singular while the full response is not.
        args = (np, np.eye(1), np.eye(1), np.eye(1), np.eye(1))
        work = SimpleNamespace(eliminate=True, dense_fits=True, info={})
        op = cp_linear.factor(*args, work)
        self.assertEqual(work.info['factorization'], 'dense')
        self.assertIn('separation', work.info['factor_fallback'])
        np.testing.assert_allclose(op.solve(np.eye(2)), [[0., 1.], [1., -1.]])
        work.dense_fits = False
        with self.assertRaises(MemoryError):
            cp_linear.factor(*args, work)

    def test_cross(self):
        # d-m > a^2 m exercises the contraction that avoids materializing E Q.
        s = SingletAverage(4, 4, 1, 16)
        c = np.linalg.qr(np.random.default_rng(42).normal(size=(s.d, s.d)))[0]
        one, two = s.cross(c[:, 1:], c[:, :1])
        for i in range(s.d-1):
            x, y = s.transition(c[:, i+1:i+2], c[:, :1])
            np.testing.assert_allclose(one[..., i], x, atol=1.e-12)
            np.testing.assert_allclose(two[..., i], y, atol=1.e-12)

    def test_exponential_hessian(self):
        # Deliberately nonstationary orbitals. Differentiate the two
        # congruences in the scalar energy twice, in the same coordinate.
        rng = np.random.default_rng(44)
        n, p, o = 6, 1, 3
        h = rng.normal(size=(n, n))
        h = (h+h.T)*.5
        b = rng.normal(size=(7, n, n))
        b = (b+b.swapaxes(1, 2))*.5
        s = SingletAverage(2, 2, 1, 8)
        c = np.array([[.6], [0.], [.8]])
        one, two = response._occupied(s.transition(c, c), p)
        g = response._partial(b, o)
        st = np.repeat([0, 1, 2], [p, o-p, n-o])
        i, j = np.where(st[:, None] > st)
        mat = response._orbital_hessian(np, h, b, g, (one, two), i, j, p)
        np.testing.assert_allclose(mat, mat.T, atol=1.e-12, rtol=0.)
        for _ in range(5):
            v = rng.normal(size=len(i))
            x = np.zeros((n, n))
            x[i, j], x[j, i] = v, -v
            dh = response._rotate(h, x)
            db = response._rotate(b, x)
            d2g = response._partial(b, o, response._rotate(db, x))+2*response._partial(db, o)
            exact = (np.sum(one*response._rotate(dh, x)[:o, :o]) + .5*np.sum(two*d2g[:o]))
            self.assertAlmostEqual(exact, v @ mat @ v, delta=1.e-10)

    def test_masked_json(self):
        mask = ~np.eye(2, dtype=bool)
        nac = np.zeros((2, 2, 1, 3))
        nac[mask] = np.nan
        values = dict(degenerate=mask, nac=nac)
        self.assertIsNone(for_json(values)["nac"][0, 1, 0, 2])
        self.assertTrue(np.isnan(nac[0, 1]).all())
        nac[0, 0] = np.nan
        with self.assertRaises(ArithmeticError):
            for_json(values)


if __name__ == "__main__":
    unittest.main()
