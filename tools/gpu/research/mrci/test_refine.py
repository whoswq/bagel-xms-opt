# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of device-resident corrections and shared-block physical acceptance."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from .csf_offload import davidson
from .csf_refine import _Algebra, _Preconditioner, verify_block
from .csf_stream import StreamHamiltonian
from .offload import solve
from .test_csf import random_problem
from .test_offload import small_problem
from .test_stream import _case


def _dense():
    op, h = small_problem()
    op.constant = -229.
    a = (h-op.constant*np.eye(op.dim)).astype(np.float32)
    op.apply_reduced = lambda x: a@x
    op.apply_approx = lambda x: op.apply_reduced(x.astype(np.float32))+op.constant*x
    e, c = np.linalg.eigh(op.hpp)
    return op, h, e[:2], c[:, :2]


class TestRefine(unittest.TestCase):
    def test_solution(self):
        op, h, e, c = _dense()
        for hist in ("fp64", "hv32"):
            r = davidson(op, e, c, 10, compact=True, mixed=True, resident_refine=True,
                         history=hist, verbose=False, chunk_bytes=80)
            self.assertEqual(r["final_stage"], "refine")
            self.assertIsNone(r["inner"]["rejected"])
            self.assertEqual(r["inner"]["vectors"], sum(r["inner"]["inner_iterations"]))
            self.assertEqual(r["validation_batches"], 1)
            np.testing.assert_allclose(r["energy_Eh"], np.linalg.eigvalsh(h)[:2], atol=2.e-11, rtol=0.)
            self.assertLessEqual(max(r["residual"]), 1.e-9)

    def test_coarse_correction(self):
        for hist in ("hv32", "fp64"):
            op, h, e, c = _dense()
            events = []
            r = davidson(op, e, c, 10, compact=True, mixed=True, history=hist,
                         resident_coarse=True, resident_refine=True, keep_previous=True,
                         progress=events.append, verbose=False, chunk_bytes=80)
            coarse = r["coarse_inner"]
            self.assertIsNone(coarse["rejected"])
            self.assertEqual(coarse["vectors"], sum(coarse["inner_iterations"]))
            self.assertTrue(r["inner"]["physical_accepted"])
            self.assertEqual(r["validation_batches"], 1)
            self.assertEqual(r["sigma_vectors"], sum(
                a["event"] in ("apply_done", "inner_done") for a in events))
            self.assertEqual(r["sigma_batches"], r["iterations"]+1+int(r["source_recomputed"])
                             +coarse["vectors"]+r["inner"]["vectors"])
            self.assertLessEqual(max(r["residual"]), 1.e-9)
            self.assertTrue(all(a["width"] <= 3*len(e) for a in events
                                if a["event"] == "iteration" and a["stage"] == "coarse"))
            np.testing.assert_allclose(r["energy_Eh"], np.linalg.eigvalsh(h)[:2], atol=2.e-11, rtol=0.)

    def test_coarse_rejection(self):
        # First displacement already overwrote a trial row. On rejection
        # the original restart must be usable, including any extra rows.
        for hist in ("hv32", "fp64"):
            op, h, e, c = _dense()
            original = op.apply_reduced
            def progress(event):
                if event["event"] == "inner_begin" and event["stage"] == "coarse" and event["root"] == 1:
                    op.apply_reduced = lambda x: -100.*x
                if event["event"] == "inner_finish":
                    op.apply_reduced = original
            r = davidson(op, e, c, 10, compact=True, mixed=True, history=hist,
                         resident_coarse=True, resident_refine=True, keep_previous=True,
                         source_policy="recompute", progress=progress, verbose=False)
            self.assertEqual(r["coarse_inner"]["rejected"], "curvature")
            self.assertEqual(len(r["coarse_inner"]["inner_iterations"]), 1)
            np.testing.assert_allclose(r["energy_Eh"], np.linalg.eigvalsh(h)[:2], atol=2.e-11, rtol=0.)
            self.assertLessEqual(max(r["residual"]), 1.e-9)

    @unittest.skipUnless(os.getenv("BAGEL_TEST_CUDA") == "1", "requires CUDA")
    def test_gpu_coarse(self):
        import cupy as cp
        op, h, e, c = _dense()
        a = cp.asarray(h)
        reduced = (a-op.constant*cp.eye(op.dim)).astype(cp.float32)
        op.xp = cp
        op.apply = lambda x: a@x
        op.apply_reduced = lambda x: reduced@x
        r = davidson(op, e, c, 10, compact=True, mixed=True, history="hv32",
                     resident_coarse=True, resident_refine=True, keep_previous=True,
                     host_kernels="openmp", source_policy="recompute", verbose=False)
        np.testing.assert_allclose(r["energy_Eh"], np.linalg.eigvalsh(h)[:2], atol=2.e-11, rtol=0.)
        for part in ("coarse_inner", "inner"):
            self.assertTrue(r[part]["device"])
            self.assertIsNone(r[part]["rejected"])
            self.assertEqual(r[part]["h2d_bytes"], 4*op.dim*(2*len(e)+2))
            self.assertEqual(r[part]["d2h_bytes"], 4*op.dim*len(e))
        self.assertLessEqual(max(r["coarse_inner"]["refresh_residual"]), 1.e-5)
        self.assertEqual(r["transfer_bytes"]+r["transfer_saved_bytes"], 16*op.dim*r["sigma_vectors"])
        self.assertEqual(r["validation_batches"], 1)

    def test_coarse_options(self):
        op, _, e, c = _dense()
        with self.assertRaisesRegex(ValueError, "requires resident"):
            davidson(op, e, c, 10, compact=True, mixed=True, resident_coarse=True)
        data, _ = _case(random_problem(1))
        with self.assertRaisesRegex(ValueError, "Quick tuning"):
            solve(data, "cpu", quick_tune=True)

    def test_restart_after_partial_failure(self):
        # Force negative curvature *after* the first displacement has been stored.
        op, h, e, c = _dense()
        op.apply_approx = lambda x: h@x
        reject = False

        def progress(event):
            nonlocal reject
            if event["event"] == "inner_begin" and event["root"] == 1:
                reject = True
                op.apply_reduced = lambda x: -100.*x
        r = davidson(op, e, c, 10, compact=True, mixed=True, history="hv32", resident_refine=True,
                     progress=progress, verbose=False)
        self.assertTrue(reject)
        self.assertEqual(r["inner"]["rejected"], "curvature")
        self.assertEqual(len(r["inner"]["inner_iterations"]), 1)
        self.assertEqual(r["final_stage"], "refine")
        np.testing.assert_allclose(r["energy_Eh"], np.linalg.eigvalsh(h)[:2], atol=2.e-11, rtol=0.)

    def test_bad_candidate(self):
        op, h, e, c = _dense()
        op.apply_approx = lambda x: h@x
        op.apply_reduced = lambda x: 10000.*x
        r = davidson(op, e, c, 10, compact=True, mixed=True, history="hv32",
                     resident_refine=True, verbose=False)
        self.assertLessEqual(max(r["residual"]), 1.e-9)
        self.assertEqual(r["validation_batches"], 2)
        self.assertEqual(r["final_stage"], "fp64")

    def test_failed_block_check(self):
        op, h, e, c = _dense()
        op.check_gemm = True
        op.apply_approx = lambda x: h@x
        for error in (lambda x: np.full(len(x), np.nan), lambda x: 1.e-4*x, lambda x: 1.e-5):
            op.apply_check = lambda x: h@x+error(x)
            r = davidson(op, e, c, 10, compact=True, mixed=True, history="hv32",
                         resident_refine=True, verbose=False)
            self.assertFalse(r["inner"]["physical_accepted"])
            self.assertEqual(r["final_stage"], "fp64")
            self.assertEqual(r["validation_batches"], 2)
            np.testing.assert_allclose(r["energy_Eh"], np.linalg.eigvalsh(h)[:2], atol=2.e-11, rtol=0.)

    def test_cpu_limit(self):
        op, h, e, c = _dense()
        r = davidson(op, e, c, 10, compact=True, mixed=True, history="hv32", resident_refine=True,
                     host_bytes=16000, verbose=False)
        self.assertEqual(r["inner"]["rejected"], "host_memory")
        np.testing.assert_allclose(r["energy_Eh"], np.linalg.eigvalsh(h)[:2], atol=2.e-11, rtol=0.)

    def test_degenerate_block(self):
        rng = np.random.default_rng(38)
        n = 113
        x = np.linalg.qr(rng.normal(size=(n, 4)))[0].T.copy()
        h = (x.T*np.array([-230., -229., -229., -228.]))@x
        x += 1.e-5*rng.normal(size=(4, 4))@x
        calls = []
        def apply(v, y, phase, row):
            calls.append((phase, row))
            y[:] = h@v
        e, res, ortho = verify_block(x, np.empty_like(x), apply, lambda *a, **kw: None, 17, -230.)
        self.assertEqual(calls, [("validation", i) for i in range(4)])
        np.testing.assert_allclose(e, [-230., -229., -229., -228.], atol=1.e-12, rtol=0.)
        self.assertLess(max(res), 1.e-12)
        self.assertLess(ortho, 1.e-12)
        self.assertLess(np.linalg.norm(h@x.T-x.T*e), 2.e-12)

    def test_feedback_inverse(self):
        data, native = _case(random_problem(1))
        op = StreamHamiltonian(data, mixed=True)
        n, k = op.dim, op.cas
        rng = np.random.default_rng(230)
        q = np.linalg.qr(rng.normal(size=(n, 2)))[0].T.copy().astype(np.float32)
        pre = _Preconditioner(op, _Algebra(np, q), op.diag.astype(np.float32))
        w = data["e_cas"][0]
        c = data["ci"][:, 0]
        pre.prepare(w, c)
        b = np.stack([native.apply(x)[k:] for x in np.eye(k, n)], axis=1)
        d = np.maximum(op.diag[k:]-w, 0.07)
        u = np.vstack([np.eye(k), -b/d[:, None]])
        mat = u@pre.inv@u.T+np.diag(np.r_[np.zeros(k), 1/d])
        r = rng.normal(size=n).astype(np.float32)
        z = np.empty_like(r)
        pre.apply(r, w, z)
        ref = (np.eye(n)-q.astype(float).T@q)@mat@r
        np.testing.assert_allclose(z, ref, atol=2.e-5, rtol=2.e-6)

    def _stream(self, backend):
        data, _ = _case(random_problem(1))
        return solve(data, backend, mixed=True, compact=True, resident_refine=True, history="hv32",
                     keep_previous=True, coarse_lock=True, verbose=False, preconditioner="cas",
                     source_policy="recompute", chunk_bytes=128)

    def test_stream(self):
        r = self._stream("cpu")
        self.assertTrue(r["inner"]["feedback"])
        self.assertIsNone(r["inner"]["rejected"])
        self.assertEqual(r["validation_batches"], 1)
        self.assertEqual(r["transfer_bytes"], 0)
        self.assertLessEqual(max(r["residual"]), 1.e-9)

    @unittest.skipUnless(os.getenv("BAGEL_TEST_CUDA") == "1", "requires CUDA")
    def test_cached_boundary(self):
        import cupy as cp
        from .csf_implicit import Schur
        from .csf_offload import _Action
        data, _ = _case(random_problem(1))
        op = StreamHamiltonian(data, cp, mixed=True, sparse="auto")
        action = _Action(op, 64, True, True)
        uncached = Schur(op, action, boundary_bytes=1)
        cached = Schur(op, action, boundary_bytes=32 << 20)
        self.assertIsNone(uncached.boundary)
        self.assertIsNotNone(cached.boundary)
        rng = np.random.default_rng(49)
        for _ in range(2):
            trial = rng.normal(size=op.dim)
            np.testing.assert_allclose(cached._project(trial), uncached._project(trial),
                                       atol=1.e-12, rtol=1.e-12)
        self.assertEqual(cached.report()["schur_transfer_bytes"], cached.boundary.bytes)
        self.assertEqual(uncached.report()["schur_h2d_bytes"], 16*op.dim)

    @unittest.skipUnless(os.getenv("BAGEL_TEST_CUDA") == "1", "requires CUDA")
    def test_gpu(self):
        r = self._stream("cuda")
        ref = self._stream("cpu")
        np.testing.assert_allclose(r["energy_Eh"], ref["energy_Eh"], rtol=0., atol=5.e-11)
        self.assertTrue(r["inner"]["device"])
        self.assertIsNone(r["inner"]["rejected"])
        self.assertEqual(r["inner"]["h2d_bytes"], 4*r["csfs"]*(2*len(r["residual"])+2))
        self.assertEqual(r["inner"]["d2h_bytes"], 4*r["csfs"]*len(r["residual"]))
        self.assertEqual(r["transfer_bytes"]+r["transfer_saved_bytes"], 16*r["csfs"]*r["sigma_vectors"])
        self.assertEqual(r["validation_batches"], 1)
        self.assertAlmostEqual(r["transfer_seconds"], r["h2d_seconds"] + r["d2h_seconds"])
        self.assertLessEqual(max(r["residual"]), 1.e-9)
        with patch("tools.gpu.research.mrci.csf_refine.available", return_value=1):
            short = self._stream("cuda")
            self.assertEqual(short["inner"]["rejected"], "device_memory")
            self.assertLessEqual(max(short["residual"]), 1.e-9)
