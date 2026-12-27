# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the package entry, its explicit controls and NPZ reference bridge."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .offload import _arguments, main
from .reference import export_reference
from .test_stream import _case, random_problem


class TestMain(unittest.TestCase):
    def test_options(self):
        base = ["reference.npz", "output.json", "--backend", "cuda", "--ozaki-library", "adapter.so",
                "--extra-roots", "1", "--follow", "--host-kernels", "openmp"]
        _, standard = _arguments(base, True)
        explicit = base + """
            --mixed --sparse --keep-previous --source-policy recompute --workspace-mib 512
            --factorized --compact-maps --coarse-lock --history hv32 --warp-panels
            --preconditioner host-schur --fast-fp32 --resident-refine --resident-coarse
            --tune-gemm --quick-tune --cache-mib 128 --check-ozaki20""".split()
        _, manual = _arguments(explicit, False)
        self.assertEqual(standard, manual)
        _, plain = _arguments(base[:2], True)
        self.assertFalse(plain["follow"] or plain["extra_roots"] or plain["check_ozaki20"])
        self.assertEqual((plain["max_space"], plain["maxiter"], plain["tol"]), (20, 160, 1.e-9))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            _arguments([*base, "--precision", "fp64"], True)

    def _round_trip(self, backend):
        data, _ = _case(random_problem(1))
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            src = Path(folder)/"cas.npz"
            np.savez(src, **data)
            results = []
            for precision in ("mixed", "fp64"):
                dest = src.with_name(precision+".json")
                progress = dest.with_suffix(".jsonl")
                args = [str(src), str(dest), "--backend", backend, "--precision", precision,
                        "--progress", str(progress)]
                main(args, optimized=True)
                result = json.loads(dest.read_text())
                self.assertEqual(result["backend"], backend)
                self.assertFalse(result["point_group"])
                self.assertEqual(result["mixed"], precision == "mixed")
                self.assertLessEqual(max(result["residual"]), 1.e-9)
                self.assertEqual(json.loads(progress.read_text().splitlines()[-1])["event"], "done")
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(args, optimized=True)
                results.append(result)
            a, b = results
            np.testing.assert_allclose(a["energy_Eh"], b["energy_Eh"], rtol=0., atol=5.e-11)
            np.testing.assert_allclose(a["cas_weight"], b["cas_weight"], rtol=0., atol=1.e-9)
            for r in results:
                w = np.array(r["cas_weight"])
                e = np.array(r["energy_Eh"])
                expected = e + (e-r["cas_reference_Eh"])*(1.-w)/w
                np.testing.assert_allclose(r["plus_q_Eh"], expected, rtol=1.e-13, atol=1.e-12)

    def test_cpu(self):
        self._round_trip("cpu")

    @unittest.skipUnless(os.getenv("BAGEL_TEST_CUDA") == "1", "requires CUDA")
    def test_cuda(self):
        self._round_trip("cuda")

    def test_reference_layout(self):
        # A single normalized column in the CAS(4,4) singlet space. The
        # binary export is column-major, with the auxiliary index first.
        mol = {"geometry": [{"atom": "He", "xyz": [0., 0., 0.]}]}
        blocks = [mol, {}, {"nact": 4, "nelec": 4}, {"nstate": 1}]
        b = np.array([np.diag(np.arange(5.)), np.eye(5)])
        w = np.array([[2., 1.], [0., 3.]])
        with TemporaryDirectory() as folder:
            path = Path(folder)/"data.bin"
            with path.open("wb") as f:
                np.array([5, 2, 5, 1, 4, 0, 4, 20, 1], dtype="=i8").tofile(f)
                for item in ([1., 0., -1.], np.eye(5), np.eye(20, 1), np.eye(5), np.eye(5), w, b):
                    np.asarray(item, dtype="=f8").ravel(order="F").tofile(f)
                np.arange(20, dtype="=u8").tofile(f)
            ref = export_reference(path, blocks, 1)
            np.testing.assert_array_equal(ref["df"], np.einsum("ab,bij->aij", w, b))
            self.assertEqual(ref["ci"].shape, (20, 1))
            with path.open("ab") as f:
                f.write(b"!")
            with self.assertRaises(ValueError):
                export_reference(path, blocks, 1)
