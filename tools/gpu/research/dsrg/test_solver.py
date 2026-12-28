# SPDX-License-Identifier: GPL-3.0-or-later
"""Execution, lowering and input contract for the spin-free energy program."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import __main__, codegen
from ._oracle import fixture
from .solver import Blocks, solve, _contract


class TestExecution(unittest.TestCase):
    def test_generated(self):
        self._compare("cpu")

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_generated_cuda(self):
        import cupy as cp
        with cp.cuda.Stream(non_blocking=True):
            self._compare("cuda")

    def _compare(self, device):
        data = fixture(2, 2, 2, 2)
        raw = solve(data, optimize=False)
        out = solve(data, backend=device)
        self.assertEqual(out["backend"], device)
        self.assertIsNone(out["fallback"])
        self.assertEqual(len(out["sectors"]), 8)
        for k, v in raw["sectors"].items():
            np.testing.assert_allclose(v, out["sectors"][k], rtol=0., atol=3.e-13, err_msg=k)
        self.assertGreater(out["pair"]["pair_tiles"], 0)
        self.assertLess(np.max(abs(out["heff"]-raw["heff"])), 3.e-13)
        init = solve(data, backend=device, s=0.)
        np.testing.assert_array_equal(init["heff"], init["h0"])
        for r in (init, out):
            v, h = r["vectors"], r["heff"]
            np.testing.assert_allclose(v.T @ v, np.eye(len(v)), rtol=0., atol=3.e-13)
            np.testing.assert_allclose(h @ v, v*r["energies"], rtol=0., atol=3.e-13)
            np.testing.assert_allclose(h, r["h0"]+sum(r["sectors"].values()),
                                       rtol=0., atol=3.e-13)

    def test_external_tiles(self):
        rng = np.random.default_rng(499)
        p, a, n = 5, 3, 15
        b = rng.normal(size=(n, p+a, 9))
        f = rng.normal(size=(n, n))
        blocks = Blocks(np, b, f, np.arange(n), p, a, np.eye(a), 0.5)
        for label in ("0h1p", "1h0p", "1h1p", "1h2p", "2h1p"):
            terms = codegen.program()[label]
            keys = sorted({term.left for term in terms})
            m, t = blocks.amplitudes(keys)
            full = _contract(np, m, t, terms, False)
            size = 8*(2*sum(w.size for w in m.values())+6*max(w.size for w in m.values()))
            tiles = list(blocks.tiles(keys, size//2))
            self.assertGreater(len(tiles), 1)
            accum = {r: np.zeros_like(y) for r, y in full.items()}
            for tile in tiles:
                add = _contract(np, *tile.amplitudes(keys), terms, True)
                for rank, y in add.items():
                    accum[rank] += y
            for r in accum:
                np.testing.assert_allclose(accum[r], full[r], rtol=1.e-12, atol=1.e-11)
        with self.assertRaises(MemoryError):
            list(blocks.tiles(["cvuv"], 1))
        with self.assertRaises(MemoryError):
            list(blocks.tiles(["uvuv"], 1))

    def test_input_guards(self):
        d = fixture(1, 2, 2, 1)
        frozen = dict(d, nfrozen=2)
        b = d["df"].copy()
        b[0, 1, 2] += .01
        for invalid in (frozen, dict(d, df=b), dict(d, ci=d["ci"]*1.5),
                        dict(d, ci=d["ci"]*1j), dict(d, e_cas=d["e_cas"]+.2)):
            with self.assertRaises(ValueError):
                solve(invalid)
        for kw in (dict(s=-.1), dict(s=np.nan), dict(three_body="other"), dict(backend="none")):
            with self.assertRaises(ValueError):
                solve(d, **kw)
        with self.assertRaises(MemoryError):
            solve(d, max_mib=1.e-5)
        with patch.dict(sys.modules, {"cupy": None}):
            self.assertIsNotNone(solve(d, backend="auto")["fallback"])
            with self.assertRaises(ImportError):
                solve(d, backend="cuda")

    def test_cli(self):
        with TemporaryDirectory() as wd, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            d = fixture(1, 2, 2, 1)
            path = Path(wd)/"r.npz"
            result = Path(wd)/"out.json"
            np.savez(path, **d)
            argv = ["dsrg", str(path), str(result), "--backend", "cpu"]
            with patch("sys.argv", argv+["--s", "-0.5"]), self.assertRaises(ValueError):
                __main__.main()
            self.assertFalse(result.exists())
            with patch("sys.argv", argv):
                __main__.main()
                with self.assertRaises(SystemExit):
                    __main__.main()
            j = json.loads(result.read_text())
            self.assertEqual(j["method"], "SA-DSRG-MRPT2c")
            self.assertEqual(j["s"], 0.5)
            self.assertEqual(j["backend"], "cpu")
            np.testing.assert_allclose(j["energies"], solve(d)["energies"], rtol=0., atol=1.e-13)


if __name__ == "__main__":
    unittest.main()
