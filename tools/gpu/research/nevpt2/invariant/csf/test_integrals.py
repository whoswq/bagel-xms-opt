"""Check DF, frozen-core rotation and 2h2p. Pass --cuda to also check CuPy."""
import sys
import unittest
import warnings

import numpy as np

if __package__:
    from . import integrals
else:
    import integrals


def fixture(n, c, a, q):
    rng = np.random.default_rng(316)
    h = rng.normal(size=(n, n)) * 0.01
    b = rng.normal(size=(q, n, n)) * 0.03
    dm = rng.normal(size=(a, a))
    return (h + h.T + np.diag(np.arange(n)), b + b.swapaxes(1, 2), c, a, 3.125, dm @ dm.T / a)


def reference(h, b, c, a, nuc, k, dm):
    """Explicitly downfold the frozen block, then construct both Focks."""
    eri = np.einsum("Qpq,Qrs->pqrs", b, b)

    def close(h, g, n):
        return h + 2 * np.einsum("pqii->pq", g[:, :, :n, :n]) - np.einsum("piiq->pq", g[:, :n, :n])

    h1 = close(h, eri, k)
    scalar = nuc + np.trace((h + h1)[:k, :k])
    g = eri[(slice(k, None),) * 4]
    n, p, o = len(g), c - k, c - k + a
    fc = close(h1[k:, k:], g, p)
    scalar += np.trace((h1[k:, k:] + fc)[:p, :p])
    f = fc + np.einsum("pqij,ij->pq", g[:, :, p:o, p:o], dm)
    f -= 0.5 * np.einsum("pijq,ij->pq", g[:, p:o, p:o, :], dm)
    return fc, scalar, f, g, eri


def pair_reference(g, eps, p, a, m, s):
    x = g[p + a :, :p, p + a :, :p]
    w = x * (2 * x - x.transpose(2, 1, 0, 3))
    d = eps[p + a :, None] - eps[None, :p]
    d = d[:, :, None, None] + d[None, None, :, :]
    y = np.divide(-np.expm1(-s * d * d), d, out=np.zeros_like(d), where=d != 0)
    return -np.eye(m) * np.sum(w * y), m * np.array([(w * t).sum() for t in (1, np.exp(-s * d * d), y * y)])


class IntegralChecks(unittest.TestCase):
    xp = np

    def equal(self, x, y):
        if self.xp is not np and isinstance(x, self.xp.ndarray):
            x = self.xp.asnumpy(x)
        error = np.linalg.norm(np.asarray(x) - y)
        scale = max(1.0, np.linalg.norm(x), np.linalg.norm(y))
        self.assertLessEqual(error, 1.0e-11 * scale)

    def test_core(self):
        xp = self.xp
        for n, c, a, q, k in ((12, 4, 2, 5, 1), (8, 1, 3, 7, 1), (5, 0, 4, 7, 0), (6, 3, 3, 3, 0)):
            h, b, c, a, nuc, dm = fixture(n, c, a, q)
            expected, ec, f, g0, eri = reference(h, b, c, a, nuc, k, dm)
            p, o = c - k, c - k + a
            for data in (b, np.asfortranarray(b), xp.asarray(b), eri):
                fc, g, eps, scalar, r = integrals.prepare(h, data, c, a, nuc, k, dm, xp, 8)
                self.equal(fc, r.T @ expected @ r)
                self.equal(scalar, ec)
                self.equal(r.T @ r, np.eye(len(r)))
                self.equal(r[p:o], np.eye(len(r))[p:o])
                for block in (slice(p), slice(o, None)):
                    self.equal((r.T @ f @ r)[block, block], np.diag(eps[block]))
                four = np.einsum("pqrs,pi,qj,rk,sl->ijkl", g0, r, r[:, :o], r, r[:, :o], optimize=True)
                self.equal(g, four)
                self.equal(integrals.active(g, p, a), four[(slice(p, o),) * 4])
                for got, ref in zip(
                    integrals.pair(g, eps, p, a, 3, 100.0, xp, 8), pair_reference(four, eps, p, a, 3, 100.0)
                ):
                    self.equal(got, ref)

    def test_blocked(self):
        xp = self.xp
        h, b, c, a, nuc, dm = fixture(21, 4, 2, 6)
        p, o = c - 1, c + a - 1
        e0 = integrals.prepare(h, b, c, a, nuc, 1, dm, np, 1)
        g0 = e0[1]

        class Provider:
            shape, dtype = b.shape, b.dtype

            def __init__(self):
                self.start = 0

            def __getitem__(self, s):
                assert s.start == self.start
                self.start = s.stop
                return xp.asarray(b[s])

        for cap, rect in ((0.12, True), (0.045, False)):
            source = Provider()
            profile = {}
            fc, g, eps, ec, r = integrals.prepare(h, source, c, a, nuc, 1, dm, xp, cap, profile=profile)
            self.assertEqual(source.start, len(b))
            self.assertIsInstance(g, integrals._Factors)
            self.assertEqual(g.rect is not None, rect)
            self.assertEqual(profile["gram"], "active_gram" if rect else "df_gather")
            self.equal(fc, e0[0])
            self.equal(eps, e0[2])
            self.equal(integrals.active(g, p, a), g0[(slice(p, o),) * 4])
            i = xp.arange(o, len(eps))[:, None]
            k = xp.arange(p, o)[None, :]
            for key in ((i, 0, k, 1), (i, k, 2, 1), (i, 1, i, 0), (slice(2, 6), 1, 1, 2)):
                host = tuple(xp.asnumpy(v) if xp is not np and isinstance(v, xp.ndarray) else v for v in key)
                self.equal(g[key], g0[host])
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                pair = integrals.pair(g, eps, p, a, 3, 100.0, xp, 0.004, profile=profile)
            self.assertGreater(profile["pair_tiles"], 1)
            self.assertEqual(profile["pair_device"], "cpu" if xp is np else "cuda_fused")
            for got, ref in zip(pair, pair_reference(g0, eps, p, a, 3, 100.0)):
                self.equal(got, ref)

    def test_irregular_pair(self):
        xp = self.xp
        eps = np.array([0.0, 1.0, 0.5, 0.0, 0.0, 0.5, 1.0e-12, -2.0, -1.0])
        g = np.random.default_rng(12).normal(size=(9, 4, 9, 4))
        for got, ref in zip(
            integrals.pair(xp.asarray(g), eps, 2, 2, 2, 100.0, xp, 0.002),
            pair_reference(g, eps, 2, 2, 2, 100.0),
        ):
            self.equal(got, ref)

    def test_protection(self):
        xp = self.xp
        h, b, c, a, nuc, dm = fixture(12, 4, 2, 5)
        with self.assertRaises(MemoryError):
            integrals.prepare(h, b, c, a, nuc, 1, dm, xp, 0.0001)
        with self.assertRaises(ValueError):
            integrals.prepare(h, b, c, a, nuc, c + 1, dm, xp, 1)
        b[0, -1, -1] = np.inf
        with self.assertRaises(ValueError):
            integrals.prepare(h, b, c, a, nuc, 1, dm, xp, 1)


if __name__ == "__main__":
    if "--cuda" in sys.argv:
        import cupy

        sys.argv.remove("--cuda")

        class DeviceChecks(IntegralChecks):
            xp = cupy

    unittest.main()
