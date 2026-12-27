# SPDX-License-Identifier: GPL-3.0-or-later
"""Check CAS block and Schur trial corrections independently of the solver."""

import json
import os
import unittest

import numpy as np

from .csf_implicit import Schur
from .csf_offload import _Action, davidson
from .offload import solve
from .test_csf import full_graph, random_problem
from .test_offload import DeviceVector, device, small_problem
from .test_stream import _case


class TestSchur(unittest.TestCase):

    def check(self, hpp_only=False, feedback=False, packed=False, gpu=False):
        rng = np.random.default_rng(31728)
        op, h = small_problem()
        # A non-diagonal CAS block catches an incorrect orbital orientation.
        h[0, 1] = h[1, 0] = 0.009
        h[0, 2] = h[2, 0] = -0.02
        n, k = op.dim, op.cas
        if gpu:
            op.xp = device()

        def project(x):
            x = x.a if gpu else x
            self.assertFalse(x[:k].any())
            y = h[:k, k:]@x[k:]
            return DeviceVector(y) if gpu else y

        def source(x):
            x = x.a if gpu else x
            self.assertFalse(x[k:].any())
            y = h[:, :k]@x[:k]
            return DeviceVector(y) if gpu else y

        if not hpp_only:
            op.project_cas, op.apply_cas = project, source
        action = _Action(op, 24, True)
        original = action.report()
        pre = Schur(op, action, hpp_only=hpp_only, feedback=feedback)
        roots, rows = 3, 7
        active = np.array([0, 2])
        v = rng.normal(size=(rows, n))
        hv = v@(h-h[0, 0]*np.eye(n))
        if packed:
            hv[roots:] = hv[roots:].astype(np.float32)
        tail = hv[roots:].astype(np.float32) if packed else None
        image = hv[:roots] if packed else hv
        c = rng.normal(size=(roots, k))
        c /= np.linalg.norm(c, axis=1)[:, None]
        e = h[0, 0]+np.array([-0.18, -0.13, -0.01])
        den = np.minimum(e[:, None]-op.diag, -0.07)
        residual = rng.normal(size=(roots, n))
        trial = residual/den
        b, w = trial@v.T, trial@hv.T
        expected = trial.copy()
        for i in active:
            r = residual[i, :k].copy()
            energy = e[i]
            if not hpp_only:
                r += h[:k, k:]@expected[i, k:]
                energy = c[i]@op.hpp@c[i]
            # Clip the eigenvalues of the *shifted* block independently.
            val, u = np.linalg.eigh(energy*np.eye(k)-op.hpp)
            adjusted = (u*np.minimum(val, -0.07))@u.T
            expected[i, :k] = np.linalg.solve(adjusted, r)
            if feedback:
                expected[i, k:] += (h[k:, :k]@expected[i, :k])/den[i, k:]
        pre.update(trial, b, w, active, e, c, op.diag, v, image, tail, tile=7)
        np.testing.assert_allclose(trial, expected, rtol=1.e-11, atol=1.e-11)
        np.testing.assert_allclose(b, trial@v.T, rtol=0., atol=2.e-12)
        np.testing.assert_allclose(w, trial@hv.T, rtol=0., atol=2.e-12)
        self.assertEqual(action.report(), original)
        counts = pre.report()
        self.assertEqual(counts["schur_updates"], len(active))
        self.assertEqual(counts["schur_fallbacks"], 0)
        self.assertEqual(counts["schur_phq_vectors"], len(active)*int(not hpp_only))
        self.assertEqual(counts["schur_qhp_vectors"], len(active)*int(feedback))
        unit = 8*len(active) if gpu and not hpp_only else 0
        self.assertEqual(counts["schur_h2d_bytes"], unit*(n+k*feedback))
        self.assertEqual(counts["schur_d2h_bytes"], unit*(k+n*feedback))

    def test_cas_and_schur(self):
        for gpu in (False, True):
            for packed in (False, True):
                for hpp_only, feedback in ((True, False), (False, False), (False, True)):
                    with self.subTest(gpu=gpu, packed=packed, hpp_only=hpp_only, feedback=feedback):
                        self.check(hpp_only, feedback, packed, gpu)

    def test_weak_reference(self):
        op, _ = small_problem()
        pre = Schur(op, _Action(op, 24, True), hpp_only=True)
        trial = np.ones((1, op.dim))
        v = np.ones_like(trial)
        b = trial@v.T
        pre.update(trial, b, b.copy(), np.array([0]), np.array([-230.]),
                   np.zeros((1, op.cas)), op.diag, v, v, None, 16)
        np.testing.assert_array_equal(trial, 1.)
        self.assertEqual(pre.report()["schur_fallbacks"], 1)

    def test_guards(self):
        op, _ = small_problem()
        action = _Action(op, 24, True)
        with self.assertRaises(ValueError):
            Schur(op, action)
        with self.assertRaises(ValueError):
            Schur(op, action, hpp_only=True, feedback=True)
        energy, ci = np.linalg.eigh(op.hpp)
        with self.assertRaises(ValueError):
            davidson(op, energy[:2], ci[:, :2], preconditioner="unknown", verbose=False)
        with self.assertRaises(MemoryError):
            davidson(op, energy[:2], ci[:, :2], preconditioner="feedback",
                     host_bytes=8*op.dim, verbose=False)

    def whole_solver(self, backend, mixed):
        # A small complete spin graph and an additional CAS-orthogonal root.
        args = random_problem(0, 1, 4, 4)
        args[0][np.diag_indices(6)] += [-6., 0., 0., 0., 0., 6.]
        data, _ = _case(args, roots=4)
        exact = np.linalg.eigvalsh(full_graph(*args)[0])[:5]
        q_ref = None
        plan = None
        for mode in ("diagonal", "cas", "schur", "feedback"):
            with self.subTest(mode=mode, backend=backend, mixed=mixed):
                result = solve(data, backend, preconditioner=mode, max_space=16,
                               follow=True, keep_previous=True, extra_roots=1,
                               mixed=mixed, history="hv32" if mixed else "fp64",
                               coarse_lock=mixed, verbose=False, source_policy="recompute",
                               chunk_bytes=512, dense_bytes=0, factorized=True, sparse=True)
                json.dumps(result, allow_nan=False)
                self.assertEqual(result["backend"], backend)
                self.assertEqual(result["preconditioner"], mode)
                self.assertGreater(result["restarts"], 0)
                self.assertLessEqual(max(result["residual"]), 1.e-9)
                np.testing.assert_allclose(result["energy_Eh"], exact, rtol=0., atol=1.e-11)
                stats = result["preconditioner_stats"]
                if mode == "diagonal":
                    self.assertIsNone(stats)
                    q_ref = result["plus_q_Eh"]
                    plan = result["planned_host_bytes"]
                    continue
                np.testing.assert_allclose(result["plus_q_Eh"], q_ref, rtol=0., atol=1.e-9)
                reserve = result["csfs"]*(8 if backend == "cuda" else 16)
                self.assertEqual(result["planned_host_bytes"],
                                 plan+(reserve if mode == "feedback" else 0))
                self.assertGreater(stats["schur_updates"], 0)
                self.assertEqual(stats["schur_fallbacks"], 0)
                transfers = stats["schur_phq_vectors"]+stats["schur_qhp_vectors"]
                size = 8*(result["csfs"]+result["cas_dimension"]) if backend == "cuda" else 0
                self.assertEqual(stats["schur_transfer_bytes"], size*transfers)
                self.assertEqual(result["transfer_bytes"]+result["transfer_saved_bytes"],
                                 16*result["sigma_vectors"]*result["csfs"] if backend == "cuda" else 0)

    def test_complete_graph(self):
        for mixed in (False, True):
            self.whole_solver("cpu", mixed)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_device(self):
        self.whole_solver("cuda", True)


if __name__ == "__main__":
    unittest.main()
