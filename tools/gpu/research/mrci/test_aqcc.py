# SPDX-License-Identifier: GPL-3.0-or-later
"""Entry point, resource guards, code generation and precision tests."""

from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import aqcc, aqcc_codegen, aqcc_equations
from .test_offload import small_problem
from .test_csf import full_graph, random_problem
from .csf_stream import StreamHamiltonian


class TestAQCC(unittest.TestCase):
    def test_regeneration(self):
        try:
            import sympy  # noqa: F401
        except ImportError:
            self.skipTest("Only regeneration requires SymPy")
        self.assertEqual(Path(aqcc_equations.__file__).read_text(), aqcc_codegen.generate())

    def test_guard(self):
        op, _ = small_problem()
        e, ci = np.linalg.eigh(op.hpp)
        opts = dict(verbose=False)
        with self.assertRaises(ValueError):
            aqcc.davidson(op, e, ci, 0, **opts)
        with self.assertRaises(ValueError):
            aqcc.davidson(op, e, ci, 8, method="aqcc-lrt", **opts)
        with self.assertRaises(MemoryError):
            aqcc.davidson(op, e, ci, 8, max_space=5, **opts)
        with self.assertRaises(ValueError):
            aqcc.davidson(op, e+.1, ci, 8, **opts)
        with self.assertRaises(ArithmeticError):
            aqcc.davidson(op, e, ci, 8, maxiter=1, **opts)

    def test_faulty_proposal(self):
        op, _ = small_problem()
        e, ci = np.linalg.eigh(op.hpp)
        op.apply_approx = lambda x: np.full_like(x, np.nan)
        result = aqcc.davidson(op, e, ci, 8, verbose=False, mixed=True)
        self.assertEqual(result["precision"], "fp64")
        self.assertIn("Non-Hermitian", result["precision_fallback"])
        self.assertLessEqual(max(result["residual"]), 1.e-9)

    def test_near_degenerate(self):
        op, h = small_problem()
        h[1, 1] = h[0, 0]+8.e-10
        e, ci = np.linalg.eigh(op.hpp)
        result = aqcc.davidson(op, e, ci, 8, tol=1.e-11, verbose=False, return_vectors=True)
        for i, v in enumerate(result["vectors"]):
            y = h@v-result["energy_Eh"][i]*v
            y[3:] += result["shift_Eh"][i]*v[3:]
            self.assertLess(np.linalg.norm(y), 1.e-11)
        self.assertEqual(result["root_matches"][0]["reference"], [0, 1])

    def _schur(self, xp):
        args = random_problem(1)
        args[0][np.diag_indices(6)] += [-6., -5., -.5, .5, 5., 6.]
        keys = ("h1", "df", "enuc", "nclosed", "nfrozen", "nact", "nelec_active")
        op = StreamHamiltonian(dict(zip(keys, args)), xp, factorized=True, mixed=True,
                               compact_maps=True, warp_panels=True, fast_fp32=True)
        e, ci = np.linalg.eigh(op.hpp)
        # Restart repeatedly while retaining a preceding subspace. The
        # Schur denominator on Q differs from the one on P for both roots.
        baseline = aqcc.davidson(op, e[:2], ci[:, :2], 4, verbose=False)
        for mixed in (False, True):
            for pre in ("schur", "feedback"):
                with self.subTest(preconditioner=pre, mixed=mixed):
                    result = aqcc.davidson(op, e[:2], ci[:, :2], 4, mixed=mixed,
                                           preconditioner=pre, max_space=8, verbose=False)
                    self.assertGreater(result["restarts"], 0)
                    self.assertGreater(result["schur_updates"], 0)
                    self.assertEqual(result["schur_skipped"], 0)
                    self.assertIsNone(result["precision_fallback"])
                    np.testing.assert_allclose(result["energy_Eh"], baseline["energy_Eh"],
                                               atol=2.e-11, rtol=0.)

    def test_schur(self):
        self._schur(np)

    @unittest.skipUnless(os.getenv("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_schur_cuda(self):
        import cupy as cp
        self._schur(cp)

    def test_entry(self):
        args = random_problem(1)
        args[0][np.diag_indices(6)] += [-8., -4., -.5, .6, 5., 8.]
        h, cas = full_graph(*args)
        e, ci = np.linalg.eigh(h[np.ix_(cas, cas)])
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            src = Path(temp)/"ref.npz"
            dst = src.with_suffix(".json")
            np.savez(src, h1=args[0], df=args[1], enuc=args[2], nclosed=args[3],
                     nfrozen=args[4], nact=args[5], nelec_active=args[6],
                     e_cas=e[:2], ci=ci[:, :2])
            command = ["aqcc", str(src), str(dst), "--method", "acpf", "--extra-roots", "1",
                       "--backend", "cpu", "--precision", "mixed"]
            with patch("sys.argv", command+["--maxiter", "1"]), self.assertRaises(ArithmeticError):
                aqcc.main()
            self.assertFalse(dst.exists())
            with patch("sys.argv", command):
                aqcc.main()
                with self.assertRaises(SystemExit):
                    aqcc.main()
            result = json.loads(dst.read_text())
            self.assertEqual(result["weight"], .5)
            self.assertEqual(result["extra_roots"], 1)
            self.assertEqual(result["correlated_electrons"], 4)
            self.assertEqual(result["backend"], "cpu")
            self.assertEqual(result["precision"], "mixed")
            self.assertLessEqual(max(result["residual"]), 1.e-9)
            self.assertGreater(result["approximate_vectors"], 0)
            self.assertEqual(result["refreshes"], 1)
            np.testing.assert_allclose(result["cas_energy_Eh"], e, rtol=0., atol=1.e-12)


if __name__ == "__main__":
    unittest.main()
