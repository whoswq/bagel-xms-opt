# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare projected products and contracted derivatives with full CP."""
from importlib.util import find_spec
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import derivatives, response
from .cp_iterative import Projected as Krylov, _diagonal
from .driver import for_json


def force_projected(point, backend="cpu"):
    original = response.Work.__init__

    def init(work, *args):
        original(work, *args)
        work.projected = True

    with patch.object(response.Work, "__init__", init):
        return response.prepare(point, backend=backend, integral_backend="cpu")


class Diagonal(unittest.TestCase):
    def test_cumulant_hessian(self):
        rng = np.random.default_rng(219)
        for p, a, n in ((2, 2, 6), (4, 3, 11), (0, 3, 5)):
            h = rng.normal(size=(n, n))
            b = rng.normal(size=(17, n, n))
            b += b.swapaxes(1, 2)
            r = rng.normal(size=(a, a))
            g = rng.normal(size=(a,)*4)
            one, two = response._occupied((r+r.T, g), p)
            explicit = response._density_tensor(np, h, b, one, two)
            compact = response._cumulant_tensor(np, h, b, one, two, p)
            np.testing.assert_allclose(explicit, compact, atol=1.e-10, rtol=0.)

    def test_inactive(self):
        from .cas_reference import _inactive, _occupied, _partial, _potential
        rng = np.random.default_rng(42)
        b = rng.normal(size=(23, 14, 14))
        b += b.swapaxes(1, 2)
        d = rng.normal(size=(3, 3))
        d += d.T
        one = _occupied((d, np.zeros((3,)*4)), 5)[0]
        ref = _potential(_partial(b, 8), one, 5)
        np.testing.assert_allclose(_inactive(b, d, 5, np), ref, atol=1.e-11, rtol=0.)

    def test_commutator(self):
        from .adjoint_density import _ordered
        op = response.SingletAverage(3, 4, 1, 64).hamiltonian
        d, a, k = op.d, op.a, op.a**2
        t = np.random.default_rng(191).normal(size=(k, k, k))
        x = op.op.matrix.toarray().reshape(k, d, d)
        i, j, w, f = _ordered(np, t, a)
        exact = np.einsum('uij,ipq,jqr->upr', t, x, x)
        compact = np.einsum('uv,vpq->upq', f, x)+np.einsum('uv,vpq->upq', w, x[i] @ x[j])
        np.testing.assert_allclose(exact, compact, atol=1.e-12, rtol=0.)

    def test_guga(self):
        for m, n in ((4, 4), (5, 6)):
            sol = response.SingletAverage(m, n, 2, 64)
            random = np.random.default_rng(314).normal
            b = random(size=(17, m, m))
            b += b.swapaxes(1, 2)
            g = np.einsum('Qij,Qkl->ijkl', b, b)
            h = random(size=(m, m))
            h += h.T
            exact = np.diag(sol.matrix(h, g))
            approx = _diagonal(sol.hamiltonian, h, g)
            np.testing.assert_allclose(approx, exact, atol=1.e-11, rtol=0.)


class Indefinite(unittest.TestCase):
    """Exercise the projected equations without a molecular backend."""
    @staticmethod
    def operator(xp, a, b, d, q):
        # One model state and a nontrivial embedding of its complement.
        op = Krylov.__new__(Krylov)
        op.xp, op.a, op.n, op.d, op.m = xp, xp.asarray(a), len(a), len(q), 1
        op.c, t = xp.asarray(q[:, :1]), xp.asarray(q[:, 1:])
        op.e, op.u = xp.zeros((1, 1)), None
        h = t @ xp.asarray(d) @ t.T
        j = xp.asarray(b) @ t.T
        op.op = lambda x: .5*(h @ x)
        op.mixed = SimpleNamespace(mm=xp.matmul, forward=lambda x: j @ x, reverse=lambda x: j.T @ x)
        op.diag_o = 1./xp.maximum(xp.abs(xp.diag(op.a)), 1.e-4)[:, None]
        op.inv = 1./xp.maximum(xp.abs(xp.diag(h)), 1.e-4)[:, None]
        op.info = dict(krylov_steps=0, max_krylov_steps=0, minres_steps=0, minres_rhs=0)
        return op

    def check(self, xp):
        # The orbital block is singular, yet the full condition number is
        # only 2.62. The first RHS has exactly zero curvature at PCG step 1.
        q = np.eye(2)
        op = self.operator(xp, [[0.]], [[1.]], [[1.]], q)
        rhs = xp.asarray([[1., 0.], [0., 0.], [0., 0.]])
        out = op.solve(rhs)
        self.assertTrue(bool(xp.allclose(out[:, 0], xp.asarray([-1., 0., 1.]), atol=1.e-12, rtol=0.)))
        self.assertTrue(bool(xp.all(out[:, 1] == 0.)))
        self.assertEqual(op.info['minres_rhs'], 1)
        self.assertIsNone(op.u)

        rng = np.random.default_rng(791)
        a = np.diag([1., 2., -3.])
        b = rng.normal(size=(3, 5))*.2
        d = np.diag(np.arange(1., 6.))
        q = np.linalg.qr(rng.normal(size=(6, 6)))[0]
        op = self.operator(xp, a, b, d, q)
        mat = np.block([[a, b], [b.T, d]])
        y = rng.normal(size=(8, 4))
        y[:, 0] = np.eye(8)[:, 2]
        expected = np.linalg.solve(mat, y)
        rhs = xp.asarray(np.vstack((y[:3], q[:, 1:] @ y[3:])))
        for transpose in (False, True):
            out = op.solve(rhs, transpose=transpose)
            self.assertLess(float(xp.linalg.norm(op.c.T @ out[3:])), 1.e-12)
            z = np.asarray(out) if xp is np else xp.asnumpy(out)
            np.testing.assert_allclose(z[:3], expected[:3], atol=1.e-10, rtol=0.)
            np.testing.assert_allclose(z[3:], q[:, 1:] @ expected[3:], atol=1.e-10, rtol=0.)
        self.assertGreater(op.info['minres_steps'], 0)

    def test_indefinite(self):
        with np.errstate(all="raise"):
            self.check(np)

    @unittest.skipUnless(os.environ.get('BAGEL_TEST_CUDA') == '1', 'requires CUDA')
    def test_cuda_indefinite(self):
        import cupy
        self.check(cupy)

    def test_inconsistent_system(self):
        op = self.operator(np, [[1.]], [[0.]], [[0.]], np.eye(2))
        with np.errstate(all="raise"), self.assertRaises(ValueError):
            op.solve(np.array([[0.], [0.], [1.]]))


@unittest.skipUnless(find_spec("pyscf"), "molecular reference requires PySCF")
class Projected(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyscf import gto
        mol = gto.M(atom="O 0 0 0; H 0.85 0.12 0.48; H -0.74 0.10 0.55",
                    basis="cc-pvdz", unit="Angstrom", verbose=0)
        cls.point = response.reference(mol, 4, 6, 2, nfrozen=1)
        # Force non-diagonal model energies. The projected matrix must
        # commute with changes of reference frame.
        cls.point.data['ci'] = cls.point.data['ci'] @ np.array([[.8, .6], [-.6, .8]])
        cls.full = response.prepare(cls.point)
        cls.ref = derivatives.cartesian(cls.full)

    def test_operator(self):
        left, right = self.full, force_projected(self.point)
        rng = np.random.default_rng(4)
        y = rng.normal(size=(left.linear.matrix.shape[0], 3))
        v = y[left.no:].reshape(left.q.shape[1], -1)
        x = np.concatenate((y[:left.no], (left.q @ v).reshape(-1, 3)))
        for t in (False, True):
            b = right.linear.action(x, t)
            a = left.linear.action(y, t)
            v = b[right.no:].reshape(len(left.c), -1)
            np.testing.assert_allclose(b[:right.no], a[:left.no], atol=1.e-11, rtol=0.)
            np.testing.assert_allclose((left.q.T @ v).reshape(-1, 3), a[left.no:],
                                       atol=1.e-11, rtol=0.)
        x = x[right.no:].T
        np.testing.assert_allclose(right.rdm2(x), left.rdm2(y[left.no:].T), atol=1.e-11, rtol=0.)
        v = rng.normal(size=(left.natm, 3))
        a, b = left.direction(v), right.direction(v)
        for key in a:
            np.testing.assert_allclose(a[key], b[key], atol=1.e-9, rtol=0., err_msg=key)

        one, mixed = right.linear.mixed.restrict(left.q)
        np.testing.assert_allclose(one, left.tr1.reshape(len(one), -1), atol=1.e-11, rtol=0.)
        np.testing.assert_allclose(mixed, left.linear.matrix[:left.no, left.no:],
                                   atol=1.e-11, rtol=0.)

    def check_derivatives(self, backend):
        cp = force_projected(self.point, backend)
        y = derivatives.cartesian(cp)
        self.assertEqual(y['info']['factorization'], 'projected_csf')
        self.assertLess(y['info']['worst_cp_residual'], 1.e-10)
        for key in ('gradients', 'nac', 'numerator', 'nac_pt1'):
            np.testing.assert_allclose(y[key], self.ref[key], atol=1.e-9, rtol=0., err_msg=key)

    def test_derivatives(self):
        self.check_derivatives('cpu')

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_gpu(self):
        self.check_derivatives('cuda')

    def test_selection(self):
        for roots, pairs, ext in [([1], [], True), ([], [(1, 0)], False), ([1, 0], [(0, 1)], True)]:
            y = derivatives.cartesian(self.full, roots=roots, pairs=pairs, external=ext)
            self.assertEqual(y['info']['rhs'], len(roots)+(1+ext)*len(pairs))
            np.testing.assert_allclose(y['gradients'], self.ref['gradients'][roots], atol=2.e-11)
            for key in ('nac', 'numerator', 'nac_pt1'):
                if key == 'nac_pt1' and not ext:
                    self.assertNotIn(key, y)
                    continue
                for index, pair in enumerate(pairs):
                    np.testing.assert_allclose(y[key][index], self.ref[key][pair], atol=2.e-11)
            for_json(y)
        for roots, pairs in [([], []), ([2], []), ([-1], []), ([], [(0, 0)]), ([1, 1], [])]:
            with self.assertRaises(ValueError):
                derivatives.cartesian(self.full, roots=roots, pairs=pairs)
