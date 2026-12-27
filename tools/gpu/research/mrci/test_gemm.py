# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU panel layout checks and opt-in device tests of the XMS GEMM adapter."""
import ctypes as ct
import os
import unittest

import numpy as np

from .csf_gemm import Gemm


class _HostPanels(Gemm):
    """Test packing and splitting without CUDA, using an artificial byte cost."""

    def __init__(self, workspace, pack):
        self.lib, self.cp = self, np
        self.workspace_bytes = workspace
        self.pack_bytes = pack
        self.scratch = np.empty(pack//8)
        self.pack_peak = 0
        self.moduli = 18
        self.last = None

    def csf_gemm_bytes(self, m, n, k, moduli, out):
        ct.cast(out, ct.POINTER(ct.c_size_t))[0] = 8*m*n
        return 0

    def _product(self, a, b, c, reuse, need):
        assert c.flags.c_contiguous and c.nbytes <= need <= self.workspace_bytes
        assert all(x.flags.c_contiguous or x.flags.f_contiguous for x in (a, b))
        if reuse:
            assert self.last is b
        self.last = b
        c[:] = a @ b
        return 1


class TestPanels(unittest.TestCase):
    def test_tiles(self):
        rng = np.random.default_rng(741)
        for m, k, n, batch in ((61, 15, 13, 1), (13, 15, 61, 1), (13, 15, 11, 7)):
            for order in ("C", "F"):
                a = np.array(rng.normal(size=(m, k)), order=order)
                b = np.array(rng.normal(size=((batch,) if batch > 1 else ())+(k, n)),
                             order=order)
                expected = a @ b
                for budget in (4096, 1 << 20):
                    with self.subTest(m=m, k=k, n=n, batch=batch, order=order, budget=budget):
                        op = _HostPanels(budget, 8192)
                        choice = op._choose(m, n, k, batch, order == "F")
                        out = np.empty_like(expected, order="C")
                        calls = op._run(a, b, out, choice)
                        self.assertGreaterEqual(calls, 2 if budget == 4096 else 1)
                        self.assertLessEqual(op.pack_peak, op.pack_bytes)
                        np.testing.assert_allclose(out, expected, atol=2.e-13, rtol=0.)

    def test_limits(self):
        op = _HostPanels(1 << 20, 0)
        self.assertIsNone(op._choose(2, 2, 65537, 1, False))
        self.assertIsNone(op._choose(128, 128, 1024, 4, False))
        self.assertIsNone(op._choose(65536, 65536, 16, 1, False))
        self.assertLessEqual(op._choose(65536, 8, 16, 1, False)[1], 65535)
        with self.assertRaises(ValueError):
            Gemm(None, moduli=14)
        with self.assertRaises(ValueError):
            Gemm(None, pack_bytes=-1)
        with self.assertRaises(ValueError):
            Gemm(None, cache_bytes=-1)
        with self.assertRaises(ValueError):
            Gemm(None, quick_tune=True)

    def test_balanced_tiles(self):
        op = _HostPanels(8*10*10*4, 1 << 16)
        op.tune = True
        # Eight panels fit as 4+4. Nine split evenly into 3+3+3.
        self.assertEqual(op._choose(10, 10, 10, 8, False)[1], 4)
        self.assertEqual(op._choose(10, 10, 10, 9, False)[1], 3)

    def test_quick_panels(self):
        rng = np.random.default_rng(218)
        m, k, n = 17, 19, 128
        op = _HostPanels(8*m*n*8, 8*(m+k)*n*8)
        op.tune = True
        self.assertEqual(op._choose(m, n, k, 30, False)[1], 8)
        op.quick_tune = True
        # The largest panel is eight batches. Prefer an exact divisor
        # nearby, then a cheap remainder, then ordinary balanced tiles.
        for count, width in ((30, 6), (29, 7), (27, 7)):
            a = rng.normal(size=(m, k))
            b = rng.normal(size=(count, k, n))
            plan = op._choose(m, n, k, count, False)
            self.assertEqual(plan[1], width)
            y = np.empty((count, m, n))
            op._run(a, b, y, plan)
            np.testing.assert_allclose(y, a@b, atol=2.e-13, rtol=0.)


@unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1" and
                     os.environ.get("BAGEL_CSF_GEMM_LIBRARY"), "requires CUDA and libcsfgemm")
class TestDevice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp
        cls.path = os.environ["BAGEL_CSF_GEMM_LIBRARY"]

    def test_layouts(self):
        cp = self.cp
        with cp.cuda.Stream(non_blocking=True):
            rng = cp.random.RandomState(493)
            for moduli in (18, 20):
                scratch = cp.empty(300000, dtype=cp.float64)
                with Gemm(self.path, moduli=moduli, adaptive=False, scratch=scratch) as op:
                    a = rng.standard_normal((193, 512))
                    b = rng.standard_normal((512, 157))
                    for left in (a, cp.asfortranarray(a)):
                        for right in (b, cp.asfortranarray(b)):
                            z = op(left, right)
                            cp.testing.assert_allclose(z, left @ right, rtol=1.e-12, atol=1.e-12)
                    # Reuse input addresses with new values between calls.
                    b *= -1.
                    cp.testing.assert_allclose(op(a, b), a @ b, rtol=1.e-12, atol=1.e-12)
                    t = rng.standard_normal((5, 512, 157))
                    cp.testing.assert_allclose(op(a, t), a @ t, rtol=1.e-12, atol=1.e-12)
                    u = rng.standard_normal((5, 193, 512))
                    cp.testing.assert_allclose(op(u, b), u @ b, rtol=1.e-12, atol=1.e-12)
                    stats = op.stats()
                    self.assertGreater(stats["ozaki_calls"], 0)
                    self.assertEqual(stats["ozaki_rejected"], 0)
                    self.assertLessEqual(stats["work_bytes"], op.workspace_bytes)
                    self.assertLessEqual(stats["pack_peak"], scratch.nbytes)
                    self.assertGreater(stats["pack_peak"], 0)

    def test_reference_and_screen(self):
        cp = self.cp
        # This exact dot is sensitive to loss of low bits in INT8 GEMM.
        a = cp.ones((195, 26222))
        for moduli in (18, 20):
            with Gemm(self.path, moduli=moduli, adaptive=False) as op:
                z = op(a, a.T)
                cp.testing.assert_allclose(z, 26222., atol=1.e-9, rtol=0.)
                self.assertEqual(op.stats()["ozaki_calls"], 1)
                a[0, 0] = cp.nan
                self.assertTrue(bool(cp.isnan(op(a, a.T)[0, 0])))
                self.assertEqual(op.stats()["fp64_calls"], 1)
                a[0, 0] = 1.

    def test_snapshot(self):
        cp = self.cp
        rng = cp.random.RandomState(123)
        with Gemm(self.path, adaptive=False, tune=True, cache_bytes=10 << 20) as op:
            # The second example places the fixed operand on the cuBLAS
            # left by reversing the broadcast product. Its edges are odd.
            for a, b in ((rng.standard_normal((1024, 512)), rng.standard_normal((512, 512))),
                         (rng.standard_normal((1023, 1027)), rng.standard_normal((3, 1027, 175)))):
                fixed, varying = (b, a) if b.ndim == 2 else (a, b)
                original = fixed.copy()
                cp.testing.assert_allclose(op(a, b), a @ b, rtol=1.e-12, atol=1.e-12)
                before = op.stats()
                varying *= -0.5
                cp.testing.assert_allclose(op(a, b), a @ b, rtol=1.e-12, atol=1.e-12)
                cp.testing.assert_array_equal(original, fixed)
                reused = op.stats()
                self.assertGreater(reused["ozaki_reuse"], before["ozaki_reuse"])
                fixed[0, 0] += 17.
                cp.testing.assert_allclose(op(a, b), a @ b, rtol=1.e-12, atol=1.e-12)
                after = op.stats()
                self.assertEqual(after["cache_changes"], reused["cache_changes"]+1)
                self.assertEqual(after["ozaki_reuse"], reused["ozaki_reuse"])
                fixed[0, 0] = cp.nan
                self.assertTrue(bool(cp.isnan(op(a, b)).any()))
                self.assertGreater(op.stats()["fp64_calls"], after["fp64_calls"])

    def test_tune_strides(self):
        cp = self.cp
        rng = cp.random.RandomState(139)
        a = rng.standard_normal((16, 257, 355))[:, :192, :]
        b = rng.standard_normal((355, 209))
        c = rng.standard_normal((16, 417, 211))[:, :355, :]
        with Gemm(self.path, tune=True, pack_bytes=64 << 20) as op:
            for left, right in ((a, b), (b.T, c)):
                for _ in range(3):
                    cp.testing.assert_allclose(op(left, right), left @ right,
                                               rtol=1.e-12, atol=1.e-12)
            stats = op.stats()
            self.assertGreaterEqual(stats["ozaki_probes"], 2)
            self.assertEqual(stats["timed"], 2)
            self.assertLessEqual(stats["pack_peak"], op.pack_bytes)
        with Gemm(self.path, tune=True, pack_bytes=1024) as op:
            cp.testing.assert_allclose(op(a, b), a @ b, rtol=1.e-12, atol=1.e-12)
            self.assertEqual(op.stats()["bypassed"], 1)

    def test_snapshot_edges(self):
        cp = self.cp
        rng = cp.random.RandomState(7201)
        m, k, n = 1023, 1027, 211
        with Gemm(self.path, tune=True, adaptive=False, workspace_bytes=192 << 20,
                  cache_bytes=10 << 20) as op:
            # Choose a nondivisible batch to change the cuBLAS shape at
            # the end of every call. The next call must recheck the shape.
            length = next(i for i in range(11, 47)
                          for w in (op._choose(m, n, k, i, False)[1],)
                          if i > 2*w and i % w)
            b = rng.standard_normal((length, k, n))
            first = rng.standard_normal((m, k))
            second = rng.standard_normal((m, k))
            view = rng.standard_normal((m, k+7))[:, :k]
            first[0, 0] = 0.
            for a in (second, first, cp.asfortranarray(second), view, first):
                cp.testing.assert_allclose(op(a, b), a @ b, atol=1.e-12, rtol=1.e-12)
                b *= -0.75
            before = op.stats()
            # A zero scalar assignment can become a zero-fill on the GPU.
            # Write the sign bit explicitly to distinguish -0 from +0.
            bits = first.view(cp.uint64)
            self.assertEqual(int(bits[0, 0]), 0)
            bits[0, 0] = np.uint64(1 << 63)
            self.assertEqual(int(bits[0, 0]), 1 << 63)
            cp.testing.assert_allclose(op(first, b), first @ b, atol=1.e-12, rtol=1.e-12)
            self.assertEqual(op.stats()["cache_checks"], before["cache_checks"]+1)
            self.assertEqual(op.stats()["cache_changes"], before["cache_changes"]+1)
            self.assertGreater(op.stats()["ozaki_calls"], 6)
            self.assertGreater(op.stats()["ozaki_reuse"], 0)

    def test_broadcast_memory(self):
        cp = self.cp
        rng = cp.random.RandomState(481)
        a = rng.standard_normal((1023, 1027))
        b = rng.standard_normal((23, 1027, 65))
        pool = cp.cuda.MemoryPool()
        requests = []

        def track(size):
            requests.append(size)
            return pool.malloc(size)

        with Gemm(self.path, tune=True, cache_bytes=12 << 20, pack_bytes=28 << 20) as op:
            op(a, b)
            b *= -0.5
            # A generalized ufunc with out= can allocate batch copies of
            # the shared operand only on the second, timed invocation.
            with cp.cuda.using_allocator(track):
                out = op(a, b)
            self.assertEqual(op.stats()["timed"], 1)
            self.assertGreaterEqual(max(requests), out.nbytes)
            self.assertLess(max(requests), len(b)*a.nbytes)
            cp.testing.assert_allclose(out, a @ b, atol=1.e-12, rtol=1.e-12)

            # Force a packing allocation to fail on a new shape. The native
            # fallback must not request a broadcast copy either.
            view = b[:-1]
            w = op._choose(len(a), view.shape[-1], len(a.T), len(view), False)
            refused = []

            def deny_pack(size):
                if not refused and size == 8*w[2]:
                    refused.append(size)
                    raise cp.cuda.memory.OutOfMemoryError(size, 0, 0)
                return track(size)

            requests.clear()
            with cp.cuda.using_allocator(deny_pack):
                out = op(a, view)
            self.assertEqual(len(refused), 1)
            self.assertEqual(op.stats()["bypassed"], 1)
            self.assertLess(max(requests), len(view)*a.nbytes)
            cp.testing.assert_allclose(out, a @ view, atol=1.e-12, rtol=1.e-12)

    def test_quick_independent_routes(self):
        cp = self.cp
        rng = cp.random.RandomState(985)
        m, k, n = 1024, 1025, 132
        a = rng.standard_normal((m, k))
        b = rng.standard_normal((30, k, n))
        opts = dict(tune=True, quick_tune=True, cache_bytes=10 << 20,
                    pack_bytes=8*(m+k)*n*8)
        with Gemm(self.path, moduli=18, **opts) as refresh, Gemm(self.path, moduli=20, **opts) as check:
            self.assertNotEqual(refresh.plan.value, check.plan.value)
            self.assertNotEqual(refresh._snapshot.data.ptr, check._snapshot.data.ptr)
            for op in (refresh, check):
                self.assertEqual(op.stats()["ozaki_probes"], 0)
                cp.testing.assert_allclose(op(a, b), a@b, atol=1.e-12, rtol=1.e-12)
                stats = op.stats()
                self.assertTrue(stats["quick_tune"])
                self.assertEqual(stats["ozaki_probes"], 1)
                self.assertEqual(stats["ozaki_calls"], 5)
                self.assertEqual(stats["ozaki_reuse"], 4)
                self.assertEqual(stats["ozaki_rejected"], 0)
            b *= -0.25
            for op in (check, refresh):
                cp.testing.assert_allclose(op(a, b), a@b, atol=1.e-12, rtol=1.e-12)
                self.assertEqual(op.stats()["timed"], 0)
                self.assertEqual(op.stats()["ozaki_reuse"], 9)
            a[0, 0] += 13.
            for op in (refresh, check):
                cp.testing.assert_allclose(op(a, b), a@b, atol=1.e-12, rtol=1.e-12)
                self.assertEqual(op.stats()["cache_changes"], 1)
                self.assertEqual(op.stats()["ozaki_reuse"], 13)
            a[0, 0] = cp.nan
            for op in (check, refresh):
                self.assertTrue(bool(cp.isnan(op(a, b)).any()))
                self.assertGreater(op.stats()["fp64_calls"], 0)

    def test_fallback(self):
        cp = self.cp
        with Gemm(self.path, adaptive=False, workspace_bytes=1) as op:
            a = cp.arange(32*35, dtype=cp.float64).reshape(32, 35)
            for x in (a, a[:, ::2], a.astype(cp.float32)):
                cp.testing.assert_array_equal(op(x, x.T), x @ x.T)
            self.assertEqual(op.stats()["bypassed"], 3)
            self.assertEqual(op.stats()["work_bytes"], 0)
            with cp.cuda.Stream(non_blocking=True):
                with self.assertRaises(RuntimeError):
                    op(a, a.T)


if __name__ == "__main__":
    unittest.main()
