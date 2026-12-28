# SPDX-License-Identifier: GPL-3.0-or-later
"""Unfiltered MO ranges, tiled contractions and the host Davidson driver."""
import json
import os
import unittest

import numpy as np

from .csf import Hamiltonian
from .csf_offload import _restart_space, _ritz
from .csf_stream import StreamHamiltonian
from .offload import solve
from .test_csf import random_problem, full_graph


def _case(args, roots=2):
    fields = ("h1", "df", "enuc", "nclosed", "nfrozen", "nact", "nelec_active")
    data = dict(zip(fields, args))
    original = Hamiltonian(*args)
    energies, vectors = np.linalg.eigh(original.internal[0][1])
    data.update(e_cas=energies[:roots], ci=vectors[:, :roots])
    return data, original


class TestStream(unittest.TestCase):
    def actions(self, args, xp, limit, legs=True, exchange=True, sparse=False, compact=False,
                transitions=None):
        data, h = _case(args)
        op = StreamHamiltonian(data, xp, dense_bytes=limit, workspace_bytes=1 << 20,
                               mixed=True, legs=legs, exchange=exchange, sparse=sparse,
                               factorized=compact, compact_maps=compact, warp_panels=compact,
                               sparse_transitions=transitions)
        if transitions:
            self.assertTrue(any(k.startswith("csr_") for b in op.blocks
                                for k, _, _ in getattr(b, "factors", ())))
        self.assertEqual(op.dim, h.dim)
        self.assertEqual(op.sectors, h.sectors)
        np.testing.assert_allclose(op.diag, h.diag, rtol=0., atol=2.e-12)
        np.testing.assert_allclose(op.hpp, h.internal[0][1], rtol=0., atol=2.e-12)
        rng = np.random.default_rng(493)
        def host(a):
            return a if xp is np else a.get()
        x = rng.normal(size=h.dim)
        x /= np.linalg.norm(x)
        ref = h.apply(x)
        val = host(op.apply(xp.asarray(x)))
        np.testing.assert_allclose(host(op.project_cas(xp.asarray(x))), ref[:h.cas]-op.hpp@x[:h.cas],
                                   rtol=0., atol=2.e-12)
        np.testing.assert_allclose(val, ref, rtol=0., atol=2.e-12)
        approx = host(op.apply_approx(xp.asarray(x)))
        reduced = host(op.apply_reduced(xp.asarray(x, dtype=xp.float32)))
        np.testing.assert_allclose(approx, ref, rtol=3.e-6, atol=3.e-6)
        np.testing.assert_allclose(reduced+x*op.constant, approx, rtol=3.e-6, atol=3.e-6)
        x[h.cas:] = 0.
        np.testing.assert_allclose(host(op.apply_cas(xp.asarray(x))), h.apply(x), rtol=0., atol=2.e-12)

    def test_unrestricted_orbital_ranges(self):
        # Random one-body and DF entries are dense. Include empty, doubly
        # occupied, partially occupied and non-half-filled active spaces.
        for part in ((0,), (1,), (2,), (0, 0, 2, 2), (0, 4, 2, 2),
                     (0, 1, 3, 4), (0, 2, 2, 0), (0, 2, 2, 4), (0, 2, 3, 2)):
            with self.subTest(part=part):
                self.actions(random_problem(*part), np, 0, sparse=True)

    def test_factorizations(self):
        for limit, legs, exchange in [(0, False, False), (0, True, False),
                                      (0, False, True), (1 << 29, True, True)]:
            with self.subTest(limit=limit, legs=legs, exchange=exchange):
                self.actions(random_problem(0), np, limit, legs, exchange)

    def test_two_legs(self):
        for occ in [(0, 2, 2, 2), (0, 1, 3, 4), (0, 2, 2, 0), (1, 2, 2, 4)]:
            with self.subTest(occ=occ):
                self.actions(random_problem(*occ), np, 0, sparse=True, compact=True)

    def test_sparse_transitions(self):
        for occ in [(0,), (0, 1, 3, 4), (0, 2, 3, 2), (1, 2, 2, 4), (0, 0, 4, 4)]:
            with self.subTest(occ=occ):
                self.actions(random_problem(*occ), np, 0, sparse=True, compact=True, transitions=True)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires CUDA")
    def test_sparse_transitions_cuda(self):
        import cupy
        for occ in [(0,), (0, 1, 3, 4), (0, 2, 3, 2)]:
            self.actions(random_problem(*occ), cupy, 0, sparse=True, compact=True, transitions=True)

    def test_wide_cpu_panels(self):
        from .csf_stream import _cpu_panels
        rng = np.random.default_rng(110)
        for dt in (np.float32, np.float64):
            a = rng.normal(size=(139, 154)).astype(dt)
            b = rng.normal(size=(11, 154, 17)).astype(dt)
            for budget in (0, 5*293*17*b.itemsize, 1 << 26):
                ref = a @ b
                diff = _cpu_panels(a, b, budget)-ref
                self.assertLess(np.linalg.norm(diff), 12*np.finfo(dt).eps*np.linalg.norm(ref))

    def test_strips(self):
        data, h = _case(random_problem(0))
        op = StreamHamiltonian(data, np, mixed=True, dense_bytes=0, factorized=True)
        stripped = 0
        for b in op.blocks:
            if hasattr(b, "can_strip") and b.can_strip() and b.minimum() < b.scratch():
                b.workspace = 8*b.minimum()
                stripped += 1
        self.assertGreater(stripped, 0)
        x = np.random.default_rng(73).standard_normal(op.dim)
        np.testing.assert_allclose(op.apply(x), h.apply(x), rtol=0., atol=2.e-12)
        np.testing.assert_allclose(op.apply_approx(x), h.apply(x), rtol=2.e-6, atol=3.e-6)

    def test_refresh_product(self):
        # The optional adapter must not affect the physical or CAS action.
        data, h = _case(random_problem(0))
        calls = []
        def multiply(a, b):
            calls.append((a.shape, b.shape))
            return a @ b
        op = StreamHamiltonian(data, np, mixed=True, sparse="auto", factorized=True,
                               dense_bytes=0, compact_maps=True, refresh_gemm=multiply)
        x = np.random.default_rng(283).standard_normal(op.dim)
        ref = op.apply(x)
        op.apply_approx(x)
        op.apply_cas(x)
        self.assertFalse(calls)
        np.testing.assert_allclose(op.apply_refresh(x), ref, rtol=0., atol=2.e-12)
        self.assertTrue(calls)

    def test_split_history_solver(self):
        args = random_problem(0)
        args[0][np.diag_indices(6)] += [-4., -4., 0., 0., 4., 4.]
        data, h = _case(args)
        expected = np.linalg.eigvalsh(full_graph(*args)[0])[:2]
        result = solve(data, "cpu", 10, mixed=True, history="hv32", keep_previous=True,
                       compact_maps=True, factorized=True, coarse_lock=True, dense_bytes=0,
                       source_policy="recompute", verbose=False)
        np.testing.assert_allclose(result["energy_Eh"], expected, rtol=0., atol=2.e-11)
        self.assertLess(max(result["residual"]), 1.e-9)
        self.assertGreater(result["history_saved_bytes"], 0)
        self.assertTrue(result["coarse_lock"])
        with self.assertRaises(ValueError):
            solve(data, "cpu", history="hv32")

    def test_five_roots(self):
        args = random_problem(0, 1, 4, 4)
        args[0][np.diag_indices(6)] += [-6., 0., 0., 0., 0., 6.]
        data, _ = _case(args, 5)
        values = np.linalg.eigvalsh(full_graph(*args)[0])[:5]
        settings = dict(keep_previous=True, follow=True, verbose=False,
                        source_policy="recompute", dense_bytes=0, sparse=True)
        ref = solve(data, "cpu", **settings)
        from .csf_host import load
        kernels = "openmp" if load() else "numpy"
        tested = solve(data, "cpu", **settings, history="hv32", mixed=True, coarse_lock=True,
                       compact_maps=True, factorized=True, host_kernels=kernels)
        self.assertGreater(tested["compressed_images"], 0)
        self.assertGreater(tested["restarts"], 0)
        self.assertLess(max(tested["residual"]), 1.e-9)
        np.testing.assert_allclose(tested["energy_Eh"], values, rtol=0., atol=2.e-11)
        np.testing.assert_allclose(tested["plus_q_Eh"], ref["plus_q_Eh"], rtol=0., atol=1.e-9)

    def test_tiled(self):
        rng = np.random.default_rng(47)
        h = rng.normal(size=(11, 11))
        b = rng.normal(size=(4, 11, 11))
        self.actions((h+h.T, (b+b.swapaxes(1, 2))/20, 2.1, 3, 0, 4, 4), np, 0)

    def test_restart_rank(self):
        rng = np.random.default_rng(1)
        prev = np.eye(3, 8)
        rot = rng.normal(size=(3, 11))
        rot[0] = np.eye(11)[0]
        rot = np.linalg.qr(rot.T)[0].T
        u = _restart_space(rot, prev, 12)
        self.assertEqual(u.shape, (5, 11))
        np.testing.assert_allclose(u@u.T, np.eye(len(u)), atol=1.e-13)
        self.assertIs(_restart_space(rot, prev, 6), rot)

    def test_follow_degenerate_pair(self):
        # An eigenvalue outside the original CAS span drops below the pair.
        matrix = np.diag([0., 1., 1.001, 0.85])
        basis = np.eye(4)
        e = np.array([0., 1., 1.])
        for angle in (0., .4, 1.4):
            a, b = np.cos(angle), np.sin(angle)
            c = np.array([[1., 0., 0.], [0., a, -b], [0., b, a]])
            _, _, ids = _ritz(matrix, basis, c, e, True)
            np.testing.assert_array_equal(ids, [0, 2, 3])
            w, _, _ = _ritz(matrix, basis, c, e, False)
            np.testing.assert_array_equal(w, [0., .85, 1.])

    def test_additional_davidson_root(self):
        args = random_problem(0)
        args[0][np.diag_indices(6)] += [-4., -4., 0., 0., 4., 4.]
        data, _ = _case(args)
        original = data["ci"].copy()
        res = solve(data, "cpu", mixed=True, follow=True, extra_roots=1,
                    keep_previous=True, verbose=False)
        self.assertEqual((res["input_roots"], res["extra_roots"]), (2, 1))
        self.assertTrue(all(row["weight"] > .5 for row in res["root_matches"]))
        np.testing.assert_array_equal(data["ci"], original)
        np.testing.assert_allclose(res["energy_Eh"], np.linalg.eigvalsh(full_graph(*args)[0])[:3],
                                   atol=2.e-11, rtol=0.)
        with self.assertRaises(ValueError):
            solve(data, "cpu", extra_roots=2)

    def iteration(self, backend, mixed, host):
        args = random_problem(0)
        # Separate the core and the virtuals so both physical roots carry
        # sizeable CAS weights. Davidson +Q is ill conditioned as w -> 0.
        args[0][np.diag_indices(6)] += [-4., -4., 0., 0., 4., 4.]
        data, _ = _case(args)
        exact = np.linalg.eigvalsh(full_graph(*args)[0])[:2]
        events = []
        result = solve(data, backend, 10, maxiter=180, mixed=mixed, compact=True,
                       host_kernels=host, dense_bytes=0, keep_previous=True,
                       source_policy="recompute", verbose=False, progress=events.append)
        json.dumps(result, allow_nan=False)
        np.testing.assert_allclose(result["energy_Eh"], exact, rtol=0., atol=2.e-11)
        self.assertLess(max(result["residual"]), 1.e-9)
        self.assertTrue(result["source_recomputed"])
        self.assertTrue(any(e["event"] == "restart" and e["retained"] > 2 for e in events))
        self.assertFalse(result["point_group"])
        self.assertFalse(any(result["plus_q_low_weight"]))
        n, m = result["csfs"], result["sigma_vectors"]
        if backend == "cuda":
            self.assertEqual(result["transfer_bytes"]+result["transfer_saved_bytes"], 16*n*m)
            self.assertEqual(result["cas_h2d_bytes"], 8*4*result["cas_dimension"])
        return np.array(result["plus_q_Eh"])

    def test_full_spectrum(self):
        ref = self.iteration("cpu", False, "numpy")
        test = self.iteration("cpu", True, "auto")
        np.testing.assert_allclose(ref, test, rtol=0., atol=1.e-8)

    def test_reject_budget(self):
        data, h = _case(random_problem(0))
        with self.assertRaises(MemoryError):
            solve(data, "cpu", host_bytes=3*h.dim)
        with self.assertRaises(MemoryError):
            StreamHamiltonian(data, workspace_bytes=8)
        op = StreamHamiltonian(data)
        with self.assertRaises(ValueError):
            op.apply_approx(np.zeros(op.dim))

    def test_spin_pages(self):
        from scipy.sparse import csr_matrix
        from .csf_cuda import _pages
        a = np.random.default_rng(491).normal(size=(71, 41))
        a[abs(a) < 1.8] = 0.
        a[32:64] = 0.
        a[66, 3] = 1.e-20
        for sort in (True, False):
            offsets, col, coef, row = _pages(csr_matrix(a), sort)
            back = np.zeros_like(a)
            for i, r in enumerate(row):
                sl = slice(offsets[i//32]+i%32, offsets[i//32+1], 32)
                np.add.at(back[r], col[sl], coef[sl])
            np.testing.assert_array_equal(back, a)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires CUDA")
    def test_spin_panel(self):
        import cupy
        from .csf_cuda import SpinPanel
        from scipy.sparse import csr_matrix
        rng = np.random.default_rng(669)
        a = rng.normal(size=(162, 93))
        a[abs(a) < 1.7] = 0.
        a[32:64] = 0.
        for dtype in (np.float32, np.float64):
            x = rng.normal(size=(93, 527)).astype(dtype)
            h = csr_matrix(a.astype(dtype))
            op = SpinPanel(h, cupy)
            ref = h@x
            for v in (cupy.asarray(x), cupy.asarray(x.T.copy()).T):
                np.testing.assert_allclose((op@v).get(), ref, rtol=1.e-6 if dtype==np.float32 else 1.e-13,
                                           atol=4.e-6 if dtype==np.float32 else 1.e-13)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires CUDA")
    def test_grouped_columns(self):
        import cupy as cp
        from .csf_stream import _ColumnGroup, _group_columns
        rng = np.random.default_rng(410)
        # Both external pairs are partially touched. The transfer table
        # therefore sees both signs, coincident pairs, and nontrivial folds.
        h = rng.normal(size=(25, 25))
        b = rng.normal(size=(5, 25, 25))
        data = dict(h1=h+h.T, df=0.1*(b+b.swapaxes(1, 2)), enuc=0.53, nclosed=12,
                    nfrozen=0, nact=2, nelec_active=2)
        opts = dict(mixed=True, warp_panels=True, factorized=True, compact_maps=True,
                    sparse="auto", workspace_bytes=16 << 20, dense_bytes=0)
        base = StreamHamiltonian(data, cp, **opts)
        op = StreamHamiltonian(data, cp, fast_fp32=True, **opts)
        groups = [g for g in op.proposals if isinstance(g, _ColumnGroup)]
        self.assertTrue(groups)
        self.assertLessEqual(sum(g.nbytes for g in groups), op.workspace//8)
        self.assertEqual(_group_columns(op.blocks, 0), op.blocks)
        self.assertIs(base.proposals, base.blocks)
        for _ in range(2):
            x = rng.normal(size=op.dim)
            x = cp.asarray(x/np.linalg.norm(x), dtype=cp.float32)
            ref = base.apply_reduced(x)
            y = op.apply_reduced(x)
            self.assertLess(float(cp.linalg.norm(y-ref)), 2.e-6*float(cp.linalg.norm(ref)))
        z = x.astype(cp.float64)
        cp.testing.assert_allclose(op.apply(z), base.apply(z), rtol=1.e-12, atol=1.e-12)
        cp.testing.assert_allclose(op.project_cas(z), base.project_cas(z), rtol=1.e-12, atol=1.e-12)
        z[op.cas:] = 0.
        cp.testing.assert_allclose(op.apply_cas(z), base.apply_cas(z), rtol=1.e-12, atol=1.e-12)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires CUDA")
    def test_spin_columns(self):
        import cupy as cp
        from .csf_cuda import SpinPanel
        from scipy.sparse import csr_matrix
        rng = np.random.default_rng(412)
        # Cross warp boundaries in both spin spaces. Include empty rows
        # and check addition to an existing panel in both directions.
        for batch, n, active, lower, d in ((7, 11, 4, 37, 131), (1, 3, 2, 29, 68)):
            a = rng.normal(size=(d, active*lower)).astype(np.float32)
            a[abs(a) < 2.] = 0.
            a[:4] = 0.
            a[:, 3] = 0.
            left = SpinPanel(csr_matrix(a), cp, sort=True)
            right = SpinPanel(csr_matrix(a.T), cp)
            x = cp.asarray(rng.normal(size=(batch, n, d)), dtype=cp.float32)
            ref = x @ cp.asarray(a)
            ref = ref.reshape(batch, n*active, lower).swapaxes(0, 1)
            u = right.columns(x, lower=lower)
            cp.testing.assert_allclose(u, ref, rtol=2.e-6, atol=4.e-6)
            right.columns(x, lower=lower, out=u)
            cp.testing.assert_allclose(u, 2*ref, rtol=2.e-6, atol=8.e-6)
            ref = (u.swapaxes(0, 1).reshape(-1, active*lower) @ cp.asarray(a.T)).reshape(x.shape)
            y = x.copy()
            left.columns(u, orbitals=n, out=y)
            cp.testing.assert_allclose(y, x+ref, rtol=2.e-6, atol=3.e-5)
            with self.assertRaises(ValueError):
                right.columns(x, lower=lower+1)
            with self.assertRaises(ValueError):
                left.columns(u, orbitals=n, out=u)

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires CUDA")
    def test_device(self):
        import cupy
        self.actions(random_problem(0), cupy, 0, sparse=True)
        self.actions(random_problem(0), cupy, 0, sparse=True, compact=True)
        self.actions(random_problem(0, 1, 3, 4), cupy, 1 << 30)
        ref = self.iteration("cpu", False, "numpy")
        test = self.iteration("cuda", True, "auto")
        np.testing.assert_allclose(ref, test, rtol=0., atol=1.e-8)


if __name__ == "__main__":
    unittest.main()
