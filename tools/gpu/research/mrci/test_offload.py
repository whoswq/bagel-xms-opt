# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU checks for host-resident CSF iteration, +Q and vector transfers."""

import ctypes
import json
import os
from types import SimpleNamespace
import unittest

import numpy as np

from .csf import Hamiltonian
from .csf_offload import _plan, davidson
from .test_csf import full_graph, random_problem


class DeviceVector:
    """Host test buffer exposing the device interface used by the transfer loop."""
    def __init__(self, a):
        self.a = a
        self.data = SimpleNamespace(ptr=a.ctypes.data)
        self.shape, self.flags, self.dtype = a.shape, a.flags, a.dtype

    def set(self, host, stream):
        self.a[:] = host

    def get(self, out, stream):
        out[:] = self.a

    def __getitem__(self, key):
        return DeviceVector(self.a[key])

    def view(self, dtype):
        return DeviceVector(self.a.view(dtype))

    def fill(self, value):
        self.a.fill(value)


class Stream:
    """Delay test copies until a fence to catch early reuse of a staging tile."""
    ptr = 0

    def __init__(self):
        self.queue = []
        self.position = 0

    def synchronize(self, end=None):
        end = len(self.queue) if end is None else end
        while self.position < end:
            ctypes.memmove(*self.queue[self.position])
            self.position += 1


class Event:
    def __init__(self, disable_timing):
        self.end = None

    def record(self, stream):
        self.stream = stream
        self.end = len(stream.queue)

    def synchronize(self):
        self.stream.synchronize(self.end)


def device(fail_pin=False):
    stream = Stream()

    def pin(n):
        if fail_pin:
            raise MemoryError("test allocation failure")
        return bytearray(n)

    runtime = SimpleNamespace(memcpyHostToDevice=1, memcpyDeviceToHost=2,
                              memcpyAsync=lambda d, s, n, *args: stream.queue.append((d, s, n)))
    cuda = SimpleNamespace(runtime=runtime, get_current_stream=lambda: stream,
                           alloc_pinned_memory=pin, Event=Event)
    return SimpleNamespace(cuda=cuda, empty=lambda n, dtype: DeviceVector(np.empty(n, dtype)))


def small_problem():
    # The third CAS CSF is not in the two-root seed. Its weight must still
    # enter both the full reference energy and the +Q normalization.
    rng = np.random.default_rng(101)
    n = 31
    h = rng.standard_normal((n, n))*0.015
    h += h.T.copy()
    h += np.diag(-230.+np.arange(n)*0.12)
    h[:3, :3] = np.diag([-230., -229.98, -229.8])
    h[0, 3] = h[3, 0] = 0.04
    h[1, 3] = h[3, 1] = 0.22
    h[2, 3] = h[3, 2] = 0.12
    op = SimpleNamespace(xp=np, dim=n, cas=3, diag=h.diagonal(), hpp=h[:3, :3],
                         sectors={(0, 0): slice(3), (0, 2): slice(3, 7), (2, 2): slice(7, n)},
                         apply=lambda x: h@x)
    return op, h


class TestHostDavidson(unittest.TestCase):
    def test_ill_conditioned_expansion(self):
        from .csf_offload import _guard_expansion
        rng = np.random.default_rng(325)
        v = np.linalg.qr(rng.normal(size=(121, 6)))[0].T.copy()
        h = rng.normal(size=(4, v.shape[1]))
        v[4] *= 1.00001
        v[5] += 1.e-6*v[3]-1.e-5*v[4]
        gram = np.diag([1., 1.e-9])
        cross = _guard_expansion(v, v[:4]@h.T, v[4:]@h.T, gram, np.diag([1., 1.e4]), 13)
        np.testing.assert_allclose(v@v.T, np.eye(len(v)), rtol=0., atol=1.e-13)
        np.testing.assert_allclose(cross, v[4:]@h.T, rtol=0., atol=1.e-13)

    def test_guga_restart(self):
        args = random_problem(1)
        exact, rows = full_graph(*args)
        op = Hamiltonian(*args, xp=np)
        op.hpp = exact[np.ix_(rows, rows)]
        e, ci = np.linalg.eigh(op.hpp)
        result = davidson(op, e, ci, 22, verbose=False, chunk_bytes=512)
        self.assertGreater(result["restarts"], 0)
        self.assertEqual(result["transfer_bytes"], 0)
        self.assertLessEqual(max(result["residual"]), 1.e-9)
        np.testing.assert_allclose(result["energy_Eh"], np.linalg.eigvalsh(exact)[:len(e)],
                                   atol=2.e-11, rtol=0.)

    def test_reference_and_q(self):
        op, h = small_problem()
        energy, vec = np.linalg.eigh(h)
        e, ci = np.linalg.eigh(op.hpp)
        ids = np.array([7, 9])
        for order in (np.array([0, 1]), np.array([1, 0])):
            result = davidson(op, e[order], ci[:, order], 12, 1.e-10, verbose=False,
                              reference_ids=ids[order], chunk_bytes=256)
            json.dumps(result, allow_nan=False)
            x = vec[:3, :2]
            weight = np.sum(x*x, axis=0)
            ref = np.sum(x*(op.hpp@x), axis=0)/weight
            q = energy[:2]+(energy[:2]-ref)*(1-weight)/weight
            np.testing.assert_allclose(result["energy_Eh"], energy[:2], atol=2.e-11, rtol=0.)
            np.testing.assert_allclose(result["cas_weight"], weight, atol=2.e-9, rtol=0.)
            np.testing.assert_allclose(result["cas_reference_Eh"], ref, atol=2.e-9, rtol=0.)
            np.testing.assert_allclose(result["plus_q_Eh"], q, atol=2.e-9, rtol=0.)
            self.assertEqual([r["reference"] for r in result["root_matches"]], [[9], [7]])
            self.assertGreater(np.max(weight-np.sum(x[:2]**2, axis=0)), 1.e-3)
            self.assertTrue(all(r["closure_Eh"] < 1.e-9 for r in result["correlation"]))

    def test_capacity_and_errors(self):
        op, h = small_problem()
        e, c = np.linalg.eigh(op.hpp)
        with self.assertRaises(ValueError):
            davidson(op, e[:2], c[:, :2], mixed=True, verbose=False)
        with self.assertRaises(MemoryError):
            davidson(op, e[:1], c[:, :1], host_bytes=512, verbose=False)
        with self.assertRaises(ArithmeticError):
            davidson(op, e[:2], c[:, :2], maxiter=1, verbose=False)
        with self.assertRaises(ValueError):
            davidson(op, e[:2]+0.1, c[:, :2], verbose=False)
        result = davidson(op, e[:1], c[:, :1], host_bytes=5200, chunk_bytes=256, verbose=False)
        self.assertLess(result["space"], 32)
        self.assertGreater(result["restarts"], 0)
        self.assertLessEqual(result["planned_host_bytes"], 5200)

    def test_streamed_sources(self):
        op, h = small_problem()
        e, c = np.linalg.eigh(op.hpp)
        events, seeds = [], []

        def apply_cas(x):
            self.assertFalse(x[op.cas:].any())
            seeds.append(x[:op.cas].copy())
            return h[:, :op.cas]@x[:op.cas]

        op.apply_cas = apply_cas
        op.apply_approx = lambda _: self.fail("approximate action in default FP64 mode")
        results = []
        for policy in ("keep", "recompute"):
            events.clear()
            seeds.clear()
            r = davidson(op, e[:2], c[:, :2], 10, verbose=False, chunk_bytes=256,
                         source_policy=policy, progress=events.append)
            results.append(r)
            self.assertEqual(events[0]["event"], "plan")
            self.assertEqual(events[-1]["event"], "done")
            json.dumps(events, allow_nan=False)
            self.assertEqual(sum(i["event"] == "apply_done" for i in events), r["sigma_vectors"])
            self.assertTrue(r["restarts"])
            self.assertEqual(r["source_recomputed"], policy == "recompute")
            self.assertEqual(r["cas_vectors"], len(seeds))
            self.assertEqual(len(seeds), 2 if policy == "keep" else 4)
        for key in ("energy_Eh", "plus_q_Eh", "cas_weight"):
            np.testing.assert_allclose(results[0][key], results[1][key], atol=1.e-13, rtol=0.)
        for a, b in zip(results[0]["correlation"], results[1]["correlation"]):
            for key, val in a["sectors_Eh"].items():
                self.assertAlmostEqual(val, b["sectors_Eh"][key], places=12)

    def test_mixed_refresh(self):
        op, h = small_problem()
        e, c = np.linalg.eigh(op.hpp)
        h32 = h.astype(np.float32)
        op.apply_approx = lambda x: (h32@x.astype(np.float32)).astype(np.float64)
        op.apply_cas = lambda x: h[:, :op.cas]@x[:op.cas]
        events = []
        # A narrow space forces ordinary restarts even after the FP64 refresh.
        result = davidson(op, e[:2], c[:, :2], 6, verbose=False, chunk_bytes=512,
                          source_policy="recompute", progress=events.append, mixed=True)
        json.dumps(events, allow_nan=False)
        calls = [i for i in events if i["event"] == "apply_done"]
        self.assertEqual([i["reason"] for i in events if i["event"] == "refresh"],
                         ["coarse_threshold"])
        self.assertTrue(any(i["event"] == "restart" and i["stage"] == "refine" for i in events))
        self.assertTrue(all((i["phase"] == "correction") == i["approximate"] for i in calls))
        self.assertEqual([i["phase"] for i in calls if not i["approximate"]],
                         ["source"]*2+["refresh"]*2+["validation"]*2+["recompute_source"]*2)
        self.assertEqual(result["cas_vectors"], 4)
        self.assertEqual(result["approximate_vectors"], len(calls)-8)
        self.assertLessEqual(max(result["residual"]), 1.e-9)
        self.assertGreater(result["max_asym"], 1.e-9)
        np.testing.assert_allclose(result["energy_Eh"], np.linalg.eigvalsh(h)[:2],
                                   atol=1.e-11, rtol=0.)

    def test_mixed_fallback(self):
        op, h = small_problem()
        e, c = np.linalg.eigh(op.hpp)
        for reason, error in (("asymmetry", lambda x: 0.01),
                              ("true_residual", lambda x: 4.e-5*x)):
            with self.subTest(reason=reason):
                events = []
                op.apply_approx = lambda x: h@x+error(x)
                result = davidson(op, e[:2], c[:, :2], 24, verbose=False, chunk_bytes=512,
                                  mixed=True, progress=events.append)
                self.assertEqual(result["final_stage"], "fp64")
                self.assertEqual([i["reason"] for i in events if i["event"] == "refresh"][-1],
                                 reason)
                self.assertGreater(result["approximate_vectors"], 0)
                self.assertFalse(any(i["stage"] == "fp64" and i.get("approximate") for i in events))
                self.assertEqual(result["validation_batches"], 2 if reason == "true_residual" else 1)
                self.assertEqual(result["sigma_batches"], result["iterations"]+result["validation_batches"])
                self.assertLessEqual(max(result["residual"]), 1.e-9)
                np.testing.assert_allclose(result["energy_Eh"], np.linalg.eigvalsh(h)[:2],
                                           atol=1.e-11, rtol=0.)

    def test_large_plan(self):
        # Exercise 64-bit byte accounting without allocating a large vector.
        width, _, planned, save = _plan(300437095, 4, 20, 90 << 30, 16 << 20,
                                         False, True, False, "auto")
        self.assertEqual(width, 18)
        self.assertLess(planned, 81 << 30)
        self.assertFalse(save)
        n = 300437095
        args = (n, 5, 20, 90 << 30, 16 << 20, True, True, False, "recompute", True)
        width, _, planned, save = _plan(*args, history="hv32")
        self.assertEqual(width, 20)
        self.assertLess(planned, 76 << 30)
        self.assertFalse(save)
        self.assertLess(_plan(*args)[0], width)
        with self.assertRaises(ValueError):
            _plan(*args, history="invalid")

    def test_five_roots_compressed(self):
        rng = np.random.default_rng(217)
        n, k = 97, 5
        h = rng.standard_normal((n, n))*0.003
        h += h.T.copy()
        h += np.diag(-230.+np.arange(n)*0.035)
        e = np.array([-230., -229.95, -229.92, -229.92, -229.87])
        h[:k, :k] = np.diag(e)
        reduced = (h+230.*np.eye(n)).astype(np.float32)
        refreshed = []

        def refresh(x):
            self.assertEqual(x.dtype, np.float64)
            refreshed.append(x.copy())
            return h@x

        op = SimpleNamespace(xp=np, dim=n, cas=k, diag=h.diagonal(), hpp=h[:k, :k],
                             sectors={(0, 0): slice(k), (2, 2): slice(k, n)},
                             apply=lambda x: h@x, apply_refresh=refresh,
                             apply_approx=lambda x: reduced@x.astype(np.float32)-230.*x)
        with self.assertRaises(ValueError):
            davidson(op, e, np.eye(k), 20, verbose=False, history="hv32")
        exact = np.linalg.eigvalsh(h)[:k]
        events = []
        result = davidson(op, e, np.eye(k), 20, verbose=False, mixed=True, history="hv32",
                          host_kernels="numpy", keep_previous=True, follow=True, coarse_lock=True,
                          progress=events.append, source_policy="recompute")
        self.assertEqual(len(refreshed), k)
        self.assertEqual(result["refresh_vectors"], k)
        self.assertEqual(result["history_saved_bytes"], 4*n*(20-k))
        self.assertEqual(result["compressed_images"], result["approximate_vectors"])
        self.assertEqual(result["final_history"], "hv32")
        self.assertTrue(any(i["event"] == "restart" and i["retained"] > k for i in events))
        self.assertTrue(result["source_recomputed"])
        self.assertLessEqual(max(result["residual"]), 1.e-9)
        np.testing.assert_allclose(result["energy_Eh"], exact, atol=2.e-11, rtol=0.)

    def test_history_fallback(self):
        op, h = small_problem()
        e, c = np.linalg.eigh(op.hpp)
        op.apply_refresh = lambda x: self.fail("fallback used the refinement-only action")
        for reason, error in (("asymmetry", lambda x: 0.01), ("true_residual", lambda x: 4.e-5*x)):
            with self.subTest(reason=reason):
                events = []
                op.apply_approx = lambda x: h@x+error(x)
                if reason == "true_residual":
                    # The coarse-to-refinement transition is allowed once.
                    op.apply_refresh = lambda x: h@x
                result = davidson(op, e[:2], c[:, :2], 20, verbose=False, mixed=True,
                                  history="hv32", host_kernels="numpy", progress=events.append)
                self.assertEqual([i["reason"] for i in events if i["event"] == "refresh"][-1],
                                 reason)
                self.assertEqual(result["refresh_vectors"], 0 if reason == "asymmetry" else 2)
                self.assertEqual(result["final_space"], 15)
                self.assertEqual(result["final_history"], "fp64")
                self.assertLessEqual(max(result["residual"]), 1.e-9)
                np.testing.assert_allclose(result["energy_Eh"], np.linalg.eigvalsh(h)[:2],
                                           atol=2.e-11, rtol=0.)

    def test_coarse_lock(self):
        op, h = small_problem()
        e, c = np.linalg.eigh(op.hpp)
        op.apply_approx = lambda x: h@x
        for all_small in (False, True):
            count = 2 if all_small else 1
            h[:count, 3:] *= 1.e-5
            h[3:, :count] = h[:count, 3:].T
            events = []
            result = davidson(op, e[:2], c[:, :2], 10, verbose=False, mixed=True,
                              coarse_lock=True, progress=events.append)
            iterations = [i for i in events if i["event"] == "iteration"]
            self.assertEqual(iterations[1]["width"], 2 if all_small else 3)
            self.assertEqual(iterations[1]["stage"], "refine" if all_small else "coarse")
            self.assertLessEqual(max(result["residual"]), 1.e-9)

    def test_checked_validation_falls_back_to_native(self):
        op, h = small_problem()
        e, c = np.linalg.eigh(op.hpp)
        op.apply_approx = lambda x: h@x
        op.check_gemm = object()
        op.apply_check = lambda x: h@x+0.01
        events = []
        result = davidson(op, e[:2], c[:, :2], 10, verbose=False, mixed=True,
                          history="hv32", progress=events.append)
        self.assertIn("true_residual", [r["reason"] for r in events if r["event"] == "refresh"])
        self.assertEqual(result["checked_gemm_vectors"], 2)
        self.assertEqual(result["validation_batches"], 2)
        self.assertEqual(result["final_history"], "fp64")
        self.assertLessEqual(max(result["residual"]), 1.e-9)

    def test_refresh_rejected(self):
        op, h = small_problem()
        e, c = np.linalg.eigh(op.hpp)
        op.apply_approx = lambda x: h@x
        op.apply_refresh = lambda x: h@x+0.01
        events = []
        result = davidson(op, e[:2], c[:, :2], 10, verbose=False, mixed=True,
                          history="hv32", progress=events.append)
        reasons = [i["reason"] for i in events if i["event"] == "refresh"]
        self.assertEqual(reasons, ["coarse_threshold", "refresh_asymmetry"])
        self.assertEqual(result["refresh_vectors"], 2)
        self.assertEqual(result["final_history"], "fp64")
        self.assertLessEqual(max(result["residual"]), 1.e-9)

    def test_transport(self):
        for pinned, fail in ((True, False), (True, True), (False, False)):
            with self.subTest(pinned=pinned, fail=fail):
                op, h = small_problem()
                e, c = np.linalg.eigh(op.hpp)
                op.xp = device(fail)
                op.diag = DeviceVector(h.diagonal().copy())
                op.apply = lambda x: DeviceVector(h@x.a)
                r = davidson(op, e[:2], c[:, :2], 14, verbose=False,
                             chunk_bytes=64, pinned=pinned)
                np.testing.assert_allclose(r["energy_Eh"], np.linalg.eigvalsh(h)[:2],
                                           atol=1.e-11, rtol=0.)
                self.assertEqual(r["h2d_bytes"], op.dim*8*r["sigma_vectors"])
                self.assertEqual(r["d2h_bytes"], op.dim*8*(r["sigma_vectors"]+1))
                self.assertEqual(r["diagonal_d2h_bytes"], op.dim*8)
                self.assertEqual(r["pinned_bytes"], 128 if pinned and not fail else 0)
                self.assertEqual(bool(r["pin_fallback"]), fail)

    def test_compressed_transport(self):
        op, h = small_problem()
        e, c = np.linalg.eigh(op.hpp)
        op.constant = -228.5
        reduced = (h-op.constant*np.eye(op.dim)).astype(np.float32)
        op.apply = lambda x: DeviceVector(h@x.a)
        op.apply_reduced = lambda x: DeviceVector(reduced@x.a)
        op.apply_approx = lambda x: DeviceVector(reduced@x.a.astype(np.float32)+op.constant*x.a)
        for compact in (False, True):
            for pinned, fail in ((True, False), (True, True), (False, False)):
                with self.subTest(compact=compact, pinned=pinned, fail=fail):
                    op.xp = device(fail)
                    r = davidson(op, e[:2], c[:, :2], 10, verbose=False, chunk_bytes=24,
                                 mixed=True, history="hv32", keep_previous=True,
                                 source_policy="recompute", compact=compact, pinned=pinned)
                    self.assertGreater(r["compressed_images"], 0)
                    self.assertEqual(r["compressed_images"], r["approximate_vectors"])
                    self.assertEqual(r["reduced_vectors"], r["compressed_images"] if compact else 0)
                    expected_bytes = (8*r["sigma_vectors"]-4*r["reduced_vectors"])*op.dim
                    self.assertEqual(r["d2h_bytes"], expected_bytes)
                    self.assertLessEqual(max(r["residual"]), 1.e-9)
                    np.testing.assert_allclose(r["energy_Eh"], np.linalg.eigvalsh(h)[:2],
                                               atol=2.e-11, rtol=0.)

    def test_compact(self):
        op, h = small_problem()
        e, c = np.linalg.eigh(op.hpp)
        op.constant = -230.
        reduced = (h-op.constant*np.eye(op.dim)).astype(np.float32)

        def apply_cas(x):
            self.assertFalse(x.a[op.cas:].any())
            self.assertEqual(x.dtype, np.float64)
            return DeviceVector(h[:, :op.cas]@x.a[:op.cas])

        def apply_reduced(x):
            self.assertEqual(x.dtype, np.float32)
            self.assertEqual(x.shape, (op.dim,))
            return DeviceVector(reduced@x.a)

        op.xp = device()
        op.apply = lambda x: DeviceVector(h@x.a)
        op.apply_cas = apply_cas
        op.apply_approx = lambda x: DeviceVector((reduced@x.a.astype(np.float32)).astype(float)
                                                +op.constant*x.a)
        kwargs = dict(verbose=False, chunk_bytes=24, source_policy="recompute", mixed=True)
        baseline = davidson(op, e[:2], c[:, :2], 10, **kwargs)
        self.assertEqual(baseline["transfer_saved_bytes"], 0)
        with self.assertRaises(ValueError):
            davidson(op, e[:2], c[:, :2], 10, compact=True, **kwargs)
        del op.apply_approx
        op.apply_reduced = apply_reduced
        for pinned, fail in ((True, False), (True, True), (False, False)):
            with self.subTest(pinned=pinned, fail=fail):
                op.xp = device(fail)
                r = davidson(op, e[:2], c[:, :2], 10, compact=True, pinned=pinned, **kwargs)
                nr = r["reduced_vectors"]
                ns = r["compact_sources"]
                self.assertEqual(nr, r["approximate_vectors"])
                self.assertGreater(nr, 0)
                self.assertEqual(ns, 4)
                self.assertEqual(r["cas_h2d_bytes"], 8*ns*op.cas)
                self.assertEqual(r["reduced_h2d_bytes"], 4*nr*op.dim)
                self.assertEqual(r["reduced_d2h_bytes"], 4*nr*op.dim)
                self.assertEqual(r["d2h_bytes"], 8*op.dim*r["sigma_vectors"]-4*op.dim*nr)
                self.assertEqual(r["h2d_bytes"], r["d2h_bytes"]-8*ns*(op.dim-op.cas))
                self.assertEqual(r["transfer_bytes"]+r["transfer_saved_bytes"],
                                 baseline["transfer_bytes"])
                self.assertEqual(r["pinned_bytes"], 48 if pinned and not fail else 0)
                self.assertLessEqual(max(r["residual"]), 1.e-9)
                for key in ("energy_Eh", "plus_q_Eh", "cas_weight", "residual"):
                    np.testing.assert_allclose(r[key], baseline[key], atol=1.e-13, rtol=0.)
        exact = davidson(op, e[:2], c[:, :2], 10, verbose=False, compact=True)
        self.assertEqual(exact["reduced_vectors"], 0)
        self.assertEqual(exact["transfer_saved_bytes"], 8*2*(op.dim-op.cas))

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_device(self):
        import cupy as cp
        op, h = small_problem()
        e, c = np.linalg.eigh(op.hpp)
        op.xp, op.constant = cp, -230.
        op.diag = cp.asarray(op.diag.copy())
        full = cp.asarray(h)
        reduced = cp.asarray(h-op.constant*np.eye(op.dim), dtype=np.float32)
        op.apply = lambda x: full@x
        op.apply_reduced = lambda x: reduced@x

        def apply_cas(x):
            self.assertEqual(int(cp.count_nonzero(x[op.cas:])), 0)
            return full[:, :op.cas]@x[:op.cas]

        op.apply_cas = apply_cas
        for pinned in (True, False):
            r = davidson(op, e[:2], c[:, :2], 10, verbose=False, chunk_bytes=24,
                         mixed=True, compact=True, source_policy="recompute", pinned=pinned)
            self.assertEqual(r["compact_sources"], 4)
            self.assertGreater(r["reduced_vectors"], 0)
            self.assertEqual(r["transfer_saved_bytes"]+r["transfer_bytes"],
                             op.dim*8*(2*r["sigma_vectors"]+1))
            self.assertLessEqual(max(r["residual"]), 1.e-9)
            np.testing.assert_allclose(r["energy_Eh"], np.linalg.eigvalsh(h)[:2],
                                       atol=1.e-11, rtol=0.)


if __name__ == "__main__":
    unittest.main()
