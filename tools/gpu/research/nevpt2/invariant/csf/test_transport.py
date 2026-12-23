"""Compare orbital transport to the full singlet CSF space of small examples."""
import unittest
import os

import numpy as np
from scipy.linalg import block_diag, expm

if __package__:
    from . import graph, response, transport
else:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from csf import graph, response, transport


class Transport(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(109)
        self.a, self.ne, self.v = a, ne, v = 3, 4, 3
        full = graph.Space(a + v, ne)
        self.gen = graph.stack(full).toarray().reshape(a + v, a + v, len(full), len(full))
        self.occ = np.stack([self.gen[i, i].diagonal() for i in range(a + v)], axis=1)

    def _graph(self):
        a, ne, v = self.a, self.ne, self.v
        s0, s1, s2 = [graph.Space(a, ne - i, (1,) * i) for i in range(3)]
        rng = self.rng
        b = rng.normal(size=(v * len(s2), v * 2))
        pair = response.physical_pair(b, s2).reshape(v, len(s2), v, 2)
        x = (rng.normal(size=(len(s0), 2)), rng.normal(size=(len(s1), v, 2)), pair)
        _, r = np.linalg.qr(np.vstack([z.reshape(-1, 2) for z in x]))
        x = tuple(z @ np.linalg.inv(r) for z in x)

        # Locate sectors by virtual occupation, retaining their CSF path order.
        def select(*slots):
            occ = np.bincount(slots, minlength=v)
            return (self.occ[:, a:] == occ).all(axis=1)

        full = np.zeros((len(self.occ), 2))
        full[select()] = x[0]
        split = graph.generator(s2, graph.Space(a, ne - 2, (2, 0)), a + 1, a)
        for i in range(v):
            full[select(i)] = x[1][:, i]
            full[select(i, i)] = (split.T @ x[2][i, :, i]) / np.sqrt(2.0)
            for j in range(i + 1, v):
                full[select(i, j)] = np.sqrt(2.0) * x[2][j, :, i]
        np.testing.assert_allclose(full.T @ full, np.eye(2), atol=1.0e-14)
        return x, full

    def _lift(self, g):
        return np.einsum("pq,pqij->ij", g, self.gen)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "needs one locked GPU")
    def test_device_transport(self):
        import cupy as cp

        x, _ = self._graph()
        y, _ = self._graph()
        t = self.rng.normal(size=(6, 6))
        for scale in (1.0e-4, 0.45):
            q = expm(scale * (t - t.T))
            ref = transport.overlap(x, y, q, self.a, self.ne)
            val = transport.overlap(x, y, q, self.a, self.ne, xp=cp)
            np.testing.assert_allclose(val, ref, atol=1.0e-13, rtol=0.0)

    def test_identity_and_phases(self):
        x, u = self._graph()
        y, v = self._graph()
        for sign in (np.ones(6), np.array([-1.0, 1.0, -1.0, -1.0, -1.0, -1.0])):
            out = transport.overlap(x, y, np.diag(sign), self.a, self.ne)
            expected = u.T @ (v * np.prod(sign**self.occ, axis=1)[:, None])
            np.testing.assert_allclose(out, expected, atol=1.0e-13, rtol=0.0)
        np.testing.assert_allclose(
            transport.overlap(x, x, np.eye(6), self.a, self.ne), np.eye(2), atol=1.0e-14, rtol=0.0
        )

    def test_paired_negative_eigenvalues(self):
        # A proper rotation with two -1 eigenvalues and no negative diagonal.
        h = np.eye(3) - (2.0 / 3.0) * np.ones((3, 3))
        q = block_diag(h, h)
        k, sign = transport._rotation(q)
        np.testing.assert_allclose(expm(k) * sign, q, rtol=0.0, atol=1.0e-13)

    def test_rotations_and_connection(self):
        x, u = self._graph()
        y, v = self._graph()
        a = self.a
        g = np.zeros((6, 6))
        g[a:, :a] = self.rng.normal(size=(3, 3))
        g -= g.T
        k = block_diag(*(self.rng.normal(size=(3, 3)) for _ in range(2)))
        k -= k.T
        sign = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        q = expm(k) * sign
        full = expm(self._lift(k)) @ (v * np.prod(sign**self.occ, axis=1)[:, None])
        np.testing.assert_allclose(transport.overlap(x, y, q, a, self.ne), u.T @ full, atol=1.0e-13, rtol=0.0)
        dg = np.eye(6) + 1.0e-3 * g
        got = transport.overlap(x, y, dg @ q, a, self.ne)
        expected = u.T @ (full + 1.0e-3 * self._lift(g) @ full)
        np.testing.assert_allclose(got, expected, atol=1.0e-13, rtol=0.0)
        np.testing.assert_allclose(
            transport.overlap(y, x, (dg @ q).T, a, self.ne), got.T, atol=1.0e-13, rtol=0.0
        )
        step = 2.0e-5
        plus, minus = [transport.overlap(x, y, expm(t * g) @ q, a, self.ne) for t in (step, -step)]
        np.testing.assert_allclose(
            (plus - minus) / (2 * step), u.T @ self._lift(g) @ full, atol=2.0e-9, rtol=0.0
        )

    def test_protection(self):
        x, _ = self._graph()
        for m in (np.zeros((6, 6)), np.eye(6) * np.nan, np.eye(5), np.eye(6) * 1j):
            with self.assertRaises(ValueError):
                transport.overlap(x, x, m, self.a, self.ne)


if __name__ == "__main__":
    unittest.main()
