# SPDX-License-Identifier: GPL-3.0-or-later
"""Small CSF benchmarks independent of the generated SA-DSRG contractions."""
import os
import unittest

import numpy as np
from scipy.linalg import expm

from ._oracle import _graph, _rdms, fixture, oracle


class TestFullSpace(unittest.TestCase):
    def check_case(self, data, s, backend="cpu"):
        from .solver import solve

        h0, full, omitted = oracle(data, s)
        np.testing.assert_allclose(h0, np.diag(data["e_cas"]), rtol=0., atol=3.e-13)
        for v in omitted.values():
            self.assertLess(abs(np.trace(v)), 5.e-13)
        for mode in ("full", "no2b"):
            with self.subTest(mode=mode, backend=backend):
                result = solve(data, s=s, backend=backend, three_body=mode)
                np.testing.assert_allclose(result["h0"], h0, rtol=0., atol=3.e-12)
                expected = h0.copy()
                for key, w in full.items():
                    z = w if mode == "full" else w-omitted.get(key, 0.)
                    actual = result["sectors"].get(key, np.zeros_like(z))
                    np.testing.assert_allclose(actual, z, rtol=0., atol=3.e-12, err_msg=key)
                    expected += z
                np.testing.assert_allclose(result["heff"], expected, rtol=0., atol=3.e-12)
                np.testing.assert_allclose(result["energies"], np.linalg.eigvalsh(expected),
                                           rtol=0., atol=3.e-12)
        return full, omitted

    def test_bch_and_three_body(self):
        # Three roots in a 20-dimensional CAS embedded in 175 singlets.
        full, omitted = self.check_case(fixture(1, 4, 4, 1, roots=3), 0.5)
        self.assertTrue(all(np.linalg.norm(v) > 1.e-6 for v in full.values()))
        self.assertTrue(all(np.linalg.norm(v) > 1.e-4 for v in omitted.values()))

    def test_limits(self):
        for dims, s in [((2, 2, 2, 2, 1), 0.13), ((0, 3, 2, 2), 0.73),
                        ((2, 3, 4, 0), 1.3), ((2, 2, 2, 2, 0, 1), 0.5)]:
            with self.subTest(dims=dims, s=s):
                self.check_case(fixture(*dims), s)

    def test_rotations(self):
        """Rotate core, active and virtual orbitals, then mix all three roots."""
        from .solver import solve

        rng = np.random.default_rng(2716)
        root = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        for closed, active, ne, virtual in ((1, 4, 4, 1), (2, 2, 2, 2)):
            with self.subTest(active=active):
                data = fixture(closed, active, ne, virtual, roots=3)
                _, e, rows, _, _ = _graph(data)
                a = closed+active
                k = np.zeros_like(data["h1"])
                for sl in (slice(closed), slice(closed, a), slice(a, None)):
                    k[sl, sl] = rng.normal(size=k[sl, sl].shape)
                k = k-k.T
                u = expm(k)
                gen = np.einsum("pq,pqij->ij", k, e)[np.ix_(rows, rows)]
                rotated = dict(data, h1=u.T @ data["h1"] @ u,
                               df=np.asfortranarray(u.T @ data["df"] @ u),
                               ci=expm(-gen) @ data["ci"] @ root)
                ref, out = solve(data), solve(rotated)
                for key, z in dict(ref["sectors"], heff=ref["heff"]).items():
                    y = out["heff"] if key == "heff" else out["sectors"][key]
                    np.testing.assert_allclose(y, root.T @ z @ root, rtol=0.,
                                               atol=3.e-12, err_msg=key)

    def test_split_rdm(self):
        """Exercise partial final panels in both 3-RDM storage layouts."""
        from .density import densities

        data = fixture(1, 4, 4, 1, roots=3)
        _, e, rows, _, _ = _graph(data)
        ci = data["ci"]
        g, g2, g3 = _rdms(e[1:5, 1:5][:, :, rows][:, :, :, rows], ci)
        for full, kib in ((True, 1360), (False, 352)):
            with self.subTest(full=full):
                one, two, three, _, step = densities(np, 4, 4, ci, kib*1024, full)
                self.assertGreater(16 % step, 0)
                expected = g3 if full else np.trace(g3, axis1=-2, axis2=-1)/3
                for value, target in ((one, g), (two, g2), (three, expected)):
                    np.testing.assert_allclose(value, target, atol=5.e-14, rtol=0.)

    def test_isolated_closed_pair(self):
        # One correlated core c and one virtual v decoupled from the CAS.
        # Only h_cv = f and (cv|cv) = b**2 connect the external space.
        from .solver import solve

        s, f, b = 0.37, 0.19, 0.5
        data = fixture(1, 2, 2, 1, roots=3)
        data["df"].fill(0.)
        data["df"][0, 0, 3] = data["df"][0, 3, 0] = b
        for d in (-1.625, 0.):
            with self.subTest(delta=d):
                h = np.diag([-1., -0.6, 0.1, -1.+b*b-d])
                h[0, 3] = h[3, 0] = f
                data["h1"] = h
                ham, _, rows, _, _ = _graph(data)
                data["e_cas"], data["ci"] = np.linalg.eigh(ham[np.ix_(rows, rows)])
                result = solve(data, s=s, backend="cpu")
                singles = -2*f*f*np.expm1(-2*s*d*d)/d if d else 0.
                doubles = -b**4*np.expm1(-8*s*d*d)/(2*d) if d else 0.
                np.testing.assert_allclose(result["energies"], data["e_cas"]+singles+doubles,
                                           rtol=0., atol=3.e-13)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_device(self):
        self.check_case(fixture(1, 4, 4, 1, roots=3), 0.5, backend="cuda")


if __name__ == "__main__":
    unittest.main()
