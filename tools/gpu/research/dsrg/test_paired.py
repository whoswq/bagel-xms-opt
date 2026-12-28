# SPDX-License-Identifier: GPL-3.0-or-later
"""Same-reference decks and model-space assignments without a device."""
import unittest

import numpy as np

from ...bench.cases import CASES, DEFAULT
from ...bench.prepare import job
from .paired import compare, decks


class TestPaired(unittest.TestCase):
    def test_standard_models(self):
        for name in DEFAULT:
            with self.subTest(name=name):
                ref, xms = decks(name)
                *source, smith = job(name, "xms-caspt2", ["energy"], "gpu", reuse_df=False)["bagel"]
                self.assertEqual(ref["bagel"][0]["geometry"], source[0]["geometry"])
                self.assertEqual(ref["bagel"][2:], source[2:])
                opts = dict(smith["smith_opt"], precision="fp64", device=0)
                self.assertEqual(xms["smith"], dict(smith, ncore=CASES[name]["frozen"],
                                                    sssr=False, smith_opt=opts, orthogonal_basis=True))

    def test_assignment_and_phases(self):
        rng = np.random.default_rng(42)
        u = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        v = u[:, [0, 3, 1, 2]] * np.array([-1, 1, -1, 1])
        d = dict(energies=[-10., -9.9, -9.8, -9.7], vectors=u)
        x = dict(energy=[-11., -10.9, -10.8, -10.7], cas_to_final=v)
        r = compare(d, x)
        np.testing.assert_array_equal(r["matched_xms"], [0, 2, 3, 1])
        np.testing.assert_allclose(r["matched_weights"], 1.)
        np.testing.assert_allclose(r["ranked_delta_eV"], 0., atol=1.e-12)
        np.testing.assert_allclose(r["matched_delta_eV"], np.array([0, -1, -1, 2])*2.7211386245988)
        for bad in (dict(cas_to_final=u*2), dict(energy=x["energy"][::-1]),
                    dict(energy=[np.nan]*4), dict(cas_to_final=v[:-1])):
            with self.assertRaises(ValueError):
                compare(d, dict(x, **bad))
