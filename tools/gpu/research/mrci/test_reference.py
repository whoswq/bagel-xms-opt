# SPDX-License-Identifier: GPL-3.0-or-later
"""The private CSF export uses actual electron counts and column-major blocks."""
from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .reference import checked_input, export_reference, transform_one


class TestBridge(unittest.TestCase):
    def test_inputs(self):
        for name, ne, a in (("ox", 12, 10), ("oxirane", 6, 8), ("watertz", 8, 8)):
            path = Path(__file__).resolve().parents[4]/"examples/gpu"/name/"input.json"
            args = Namespace(command="prepare", input=path, nfrozen=1)
            blocks = checked_input(args)[0]["bagel"]
            self.assertEqual((blocks[2]["nelec"], blocks[2]["nact"]), (ne, a))
            with TemporaryDirectory() as tmp:
                args.input = Path(tmp)/"test.json"
                for electrons, orbitals in ((2, 2), (2, 3), (18, 10), (20, 12), (24, 12)):
                    blocks[2].update(nelec=electrons, nact=orbitals)
                    args.input.write_text(json.dumps(dict(bagel=blocks)))
                    job, frozen = checked_input(args)
                    self.assertEqual(job["bagel"][2]["nelec"], electrons)
                    self.assertEqual(frozen, "1")
                blocks[2]["nact"] = a
                for other in (0, 3, 2*a+2):
                    blocks[2]["nelec"] = other
                    args.input.write_text(json.dumps(dict(bagel=blocks)))
                    with self.assertRaises(ValueError):
                        checked_input(args)

    def test_raw(self):
        n, m, q, c, a, ne, states = 7, 6, 8, 1, 4, 2, 3
        rows = 10
        rng = np.random.default_rng(32)
        mo = np.linalg.qr(rng.normal(size=(n, m)))[0]
        ci = np.linalg.qr(rng.normal(size=(rows, states)))[0]
        h = rng.normal(size=(n, n))
        w = rng.normal(size=(q, q))
        raw = rng.normal(size=(q, n, n))
        raw += raw.swapaxes(1, 2)
        blocks = [dict(geometry=[dict(atom="X", xyz=[0, 0, 0])]), {},
                  dict(nelec=ne, nact=a), dict(nstate=states)]
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"data.bin"
            with p.open("wb") as f:
                np.array([n, q, m, c, a, m-a-c, ne, rows, states], dtype="=i8").tofile(f)
                for b in (np.ones(2+states), mo, ci, h+h.T, np.eye(n), w, raw):
                    b.ravel(order="F").tofile(f)
                np.arange(rows, dtype="=u8").tofile(f)
            x = export_reference(p, blocks, 1, raw_ao=True)
            y = export_reference(p, blocks, 1)
            np.testing.assert_array_equal(x["ci"], ci)
            self.assertEqual(x["nelec_active"], ne)
            z = np.einsum("pi,qj,pqk,rk->rij", mo, mo, x["raw"], x["whitener"], optimize=True)
            np.testing.assert_allclose(z, y["df"], atol=1.e-12, rtol=0.)
            blocks[2]["nelec"] = a
            with self.assertRaises(ValueError):
                export_reference(p, blocks, 1)

    def test_symmetry(self):
        h = np.array([[0., 1.], [1., 2.]])
        u = np.array([[1., -70.], [1., 71.]])
        np.testing.assert_array_equal(transform_one(h, u), u.T @ h @ u)
        h[0, 1] += 1.e-4
        with self.assertRaises(ValueError):
            transform_one(h, u)
