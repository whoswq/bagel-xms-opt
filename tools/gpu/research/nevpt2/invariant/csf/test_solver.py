"""Independent source norms, CSF operator identities, and optional device tests."""
import os
import unittest
from math import comb
import numpy as np

from . import graph
from .solver import solve, Problem, _contract
from .sigma import Hamiltonian
from .run import transform


def fixture():
    rng = np.random.default_rng(405)
    h = np.diag([-3.0, -2.0, -0.9, -0.5, 1.0, 1.3])
    b = 0.083 * rng.normal(size=(8, 6, 6))
    b = b + b.swapaxes(1, 2)
    return h, b, 2, 2, 2, 1.0, np.eye(3)


class Tests(unittest.TestCase):
    def test_convolution(self):
        rng = np.random.default_rng(393)
        for no in [3, 26]:
            nr, nf, m, k = 7, 5, 2, 6
            vals = rng.normal(size=(k, no * m, no * m))
            vals += vals.transpose(0, 2, 1)
            delta = rng.normal(size=nr)
            v = rng.normal(size=(nr, nf, no))
            y = np.zeros((k, nf * m, nf * m))
            _contract(y, vals, v, delta, m, np)
            for n in range(k):
                z = sum(
                    comb(n, i)
                    * np.einsum(
                        "r,rlu,rft,uitj->lifj",
                        delta ** (n - i),
                        v,
                        v,
                        vals[i].reshape(no, m, no, m),
                        optimize=True,
                    )
                    for i in range(n + 1)
                )
                self.assertLess(np.linalg.norm(z.reshape(nf * m, -1) - y[n]), 1.0e-11 * np.linalg.norm(y[n]))

    def test_uncontracted_source(self):
        # Full spin-free H on six spatial orbitals in a reference with
        # orbitals [core, core, active, active, virtual, virtual].
        h, b, p, a, ne, nuc, c = fixture()
        ref = Problem(h, b, p, a, ne, nuc, c, 0, np, 128)
        full = graph.Space(len(h), ne + 2 * p)
        g = np.einsum("Qij,Qkl->ijkl", b, b)
        op = Hamiltonian(full, np, 2**26).bind(h, g)
        occ = np.array([graph.generator(full, full, i, i).diagonal() for i in range(len(h))], int)
        holes = 2 * p - occ[:p].sum(0)
        particles = occ[p + a :].sum(0)
        start = np.where((holes == 0) & (particles == 0))[0]
        self.assertEqual(len(start), 3)
        x = np.zeros((len(full), 3))
        x[start] = ref.c
        y = op(x)
        np.testing.assert_allclose(x.T @ y + np.eye(3) * nuc, np.diag(ref.e + ref.ecore), atol=1.0e-12)
        for nh, nv in ((0, 1), (1, 0), (0, 2), (2, 0), (1, 1), (1, 2), (2, 1)):
            if nh + nv == 1:
                dst, src = ref._single(nh == 1, True)
                src = src.reshape(-1, 3)
                gram = src.T @ src
            else:
                dst, images = ref._double(nh, nv) if nh + nv == 2 else ref._single(nh > nv, False)
                images = images.reshape(len(dst), -1, 3)
                gram = np.zeros((3, 3))
                for coef, _ in ref._tiles(nh, nv, images.shape[1]):
                    src = np.einsum("rfu,dui->rfdi", coef, images).reshape(-1, 3)
                    gram += src.T @ src
            actual = y[(holes == nh) & (particles == nv)]
            np.testing.assert_allclose(
                gram, actual.T @ actual, atol=1.0e-12, rtol=1.0e-12, err_msg=str((nh, nv))
            )

    def test_frame(self):
        args = fixture()
        x = solve(*args)
        u = np.linalg.qr(np.random.default_rng(38).normal(size=(3, 3)))[0]
        y = solve(*args[:-1], u)
        self.assertEqual(len(x["sectors"]), 8)
        for name, k in x["sectors"].items():
            self.assertLess(np.linalg.norm(y["sectors"][name] - u.T @ k @ u), 1.0e-11)

    def test_ao(self):
        rng = np.random.default_rng(37)
        a = np.asfortranarray(rng.normal(size=(13, 9, 9)))
        c = rng.normal(size=(9, 7))
        r = rng.normal(size=(13, 13))
        ref = np.einsum("QP,Pij,ik,jl->Qkl", r, a, c, c, optimize=True)
        for cap in [0.005, 128]:
            np.testing.assert_allclose(transform(a, r, c, np, cap), ref, atol=1.0e-12, rtol=1.0e-12)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "needs one locked GPU")
    def test_packed_and_ordered(self):
        import cupy as cp

        rng = np.random.default_rng(34)
        dst = graph.Space(4, 4)
        h = rng.normal(size=(4, 4))
        b = rng.normal(size=(5, 4, 4))
        b += b.transpose(0, 2, 1)
        g = np.einsum("Qij,Qkl->ijkl", b, b)
        x = rng.normal(size=(len(dst), 7))
        for packed in (True, False):
            if not packed:
                g[0, 1, 2, 3] += 1.0e-5
            ref = Hamiltonian(dst, np, 1 << 20).bind(h, g)(x, 0.32)
            op = Hamiltonian(dst, cp, 16384).bind(cp.asarray(h), cp.asarray(g))
            self.assertEqual(op.packed, packed)
            out = cp.asnumpy(op(cp.asarray(x), 0.32))
            self.assertGreater(op.calls, 1)
            np.testing.assert_allclose(out, ref, rtol=2.0e-13, atol=2.0e-12)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "needs one locked GPU")
    def test_device(self):
        args = fixture()
        ref = solve(*args)
        result = solve(*args, device="cuda")
        for label, expected in ref["sectors"].items():
            self.assertLess(np.linalg.norm(result["sectors"][label] - expected), 1.0e-11)
        self.assertLess(np.linalg.norm(result["heff"] - ref["heff"]), 1.0e-11)
