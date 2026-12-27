# SPDX-License-Identifier: GPL-3.0-or-later
"""FP64 comparisons and in-place history checks for the optional host kernels."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from . import csf_host
from .csf_offload import davidson
from .csf_solve import decomposition
from .test_offload import small_problem


def basis(rng, rows, n):
    return np.linalg.qr(rng.standard_normal((n, rows)))[0].T.copy()


class TestHostKernels(unittest.TestCase):
    def test_staging(self):
        x = np.random.default_rng(141).normal(size=131077)
        buf, y = np.empty(len(x), np.float32), np.empty_like(x)
        self.host.stage(buf, x)
        np.testing.assert_array_equal(buf, x.astype(np.float32))
        self.host.stage(buf, x, y, constant=-230.819)
        np.testing.assert_allclose(y, -230.819*x+buf, rtol=1.e-15, atol=0.)
        with self.assertRaises(ValueError):
            self.host.stage(buf, x, x)
        with self.assertRaises(ValueError):
            self.host.stage(buf[:3], x)

    @classmethod
    def setUpClass(cls):
        cls.host = csf_host.load()
        if cls.host is None:
            raise unittest.SkipTest("requires the optional OpenMP library")

    def test_panel_transfer(self):
        rng = np.random.default_rng(880)
        shape = (307, 23)
        address = rng.integers(0, 129, size=shape, dtype=np.int32)
        address[::3] = 57  # Many conflicts, including across distant slots.
        weight = rng.standard_normal(shape)
        weight.ravel()[::11] = 0.
        for dtype in (np.float32, np.float64):
            for spin in (1, 37):
                with self.subTest(dtype=dtype, spin=spin):
                    x = rng.standard_normal((129, spin), dtype=dtype)
                    w = weight.astype(dtype)[:, :, None]
                    p = np.empty((*shape, spin), dtype=dtype)
                    x.setflags(write=False)
                    self.host.transfer(x, p, address, weight, False)
                    expected = x[address]*w
                    np.testing.assert_array_equal(p.view(np.uint8), expected.view(np.uint8))
                    # Include the layout of transposed sparse products, with
                    # signed strides on both spatial and spin axes.
                    a = rng.standard_normal((spin, address.size), dtype=dtype).T.reshape(p.shape)
                    for buf in (p, a, a[::-1, :, ::-1]):
                        buf.setflags(write=False)
                        out, ref = x.copy(), x.copy()
                        np.add.at(ref, address, buf*w)
                        self.host.transfer(out, buf, address, weight, True)
                        np.testing.assert_array_equal(out.view(np.uint8), ref.view(np.uint8))

    def test_panel_checks(self):
        x = np.ones((6, 7))
        buf = np.full((2, 3, 7), -5.)
        weight = np.ones((2, 3))
        address = np.arange(6, dtype=np.int32).reshape(2, 3)
        for write in (False, True):
            for invalid in (-1, len(x), np.iinfo(np.int32).max):
                bad = address.copy()
                bad[-1, -1] = invalid
                with self.assertRaises(IndexError):
                    self.host.transfer(x, buf, bad, weight, write)
                np.testing.assert_array_equal(x, 1.)
                np.testing.assert_array_equal(buf, -5.)
            for panel, table, coeff in ((x.reshape(buf.shape), address, weight),
                                        (buf, address.astype(np.int64), weight),
                                        (buf, address, weight.astype(np.float32)),
                                        (buf.astype(np.float32), address, weight),
                                        (buf[:, :-1], address, weight)):
                with self.assertRaises(ValueError):
                    self.host.transfer(x, panel, table, coeff, write)
            self.host.transfer(x, buf[:0], address[:0], weight[:0], write)
            target = x if write else buf
            target.setflags(write=False)
            with self.assertRaises(ValueError):
                self.host.transfer(x, buf, address, weight, write)
            target.setflags(write=True)
        with self.assertRaises(ValueError):
            self.host.transfer(x, buf[:, :, ::-1], address, weight, False)

    def test_projection(self):
        rng = np.random.default_rng(811)
        shift = -230.31
        for n, rows, end, tile in ((1, 0, 1, 1), (31, 0, 4, 3), (511, 2, 6, 512),
                                   (512, 3, 5, 512), (513, 2, 3, 999), (32771, 16, 20, 8192)):
            with self.subTest(n=n):
                v = basis(rng, end, n)
                hv = v*rng.uniform(shift-0.2, shift+1.5, n)
                expected = hv.copy()
                expected[rows:] -= shift*v[rows:]
                block = self.host.projection(v, hv, rows, end, shift, tile)
                np.testing.assert_array_equal(hv[:rows], expected[:rows])
                np.testing.assert_allclose(hv[rows:], expected[rows:], atol=6.e-14, rtol=0.)
                np.testing.assert_allclose(block, expected[rows:]@v.T, atol=8.e-14, rtol=0.)
                self.assertLess(np.max(abs(block[:, rows:]-block[:, rows:].T)), 8.e-14)

    def test_blocked_reductions(self):
        # Exercise complete and partial SIMD blocks on both sides of the
        # overlap, including a short coordinate tile.
        rng = np.random.default_rng(4397)
        n = 1031
        for rows in range(8, 12):
            for roots in (3, 4, 5):
                with self.subTest(rows=rows, roots=roots):
                    old = rng.standard_normal((rows, n))/np.sqrt(n)
                    image = rng.standard_normal((rows, n))/np.sqrt(n)
                    v, h = old.copy(), image.copy()
                    overlap = self.host.projection32(v, h[-roots:].astype(np.float32), 512)
                    exact = h[-roots:].astype(np.float32).astype(float)@old.T
                    np.testing.assert_allclose(overlap, exact, atol=2.e-15, rtol=0.)
                    rot = basis(rng, roots, rows)
                    diag, w = np.ones(n), np.zeros(roots)
                    trial = np.empty((roots, n))
                    _, b, c = self.host.residual(v, h, rot, w, 0., diag, trial, True, 512)
                    x, y = rot@old, rot@image
                    for val, ref in ((v[:roots], x), (h[:roots], y), (trial, -y),
                                     (b, -y@x.T), (c, -y@y.T)):
                        np.testing.assert_allclose(val, ref, atol=5.e-15, rtol=0.)

    def test_rotation_order(self):
        # Exercise all output block tails, including a tile that is shorter
        # than a strip. Compare against separate multiply and add operations.
        rng = np.random.default_rng(4401)
        cases = [(83, 17, r) for r in range(1, 12)]
        # Wide histories and page-aligned long rows use the streaming path.
        for n, rows, roots in cases + [(83, 39, 7), (1024, 17, 6)]:
            old = rng.standard_normal((rows, n))
            images = rng.standard_normal((rows, n))
            rot = rng.standard_normal((roots, rows))
            expected = np.zeros((roots, n))
            for j in range(rows):
                expected += rot[:, j, None]*old[j]
            for tile in (7, 8, 19):
                with self.subTest(n=n, rows=rows, roots=roots, tile=tile):
                    v = np.empty((rows+roots, n))
                    v[:rows] = old
                    trial = v[roots:2*roots]
                    self.host.residual(v[:rows], images.copy(), rot, np.zeros(roots), 0.,
                                       np.ones(n), trial, True, tile)
                    np.testing.assert_array_equal(v[:roots], expected)

    def test_retain_and_update(self):
        rng = np.random.default_rng(1403)
        n, rows, roots = 32771, 15, 5
        old = rng.standard_normal((rows, n))
        rot = basis(rng, roots, rows)
        # Displacements use the first half of discarded FP64 trial rows.
        for dtype in (None, np.float32, np.float64):
            with self.subTest(dtype=dtype):
                v = np.zeros((rows+roots, n))
                v[:rows] = old
                updates = None if dtype is None else v[rows:].view(dtype)[:, :n]
                if updates is not None:
                    updates[:] = rng.standard_normal(updates.shape)
                expected = v.copy()
                expected[:roots] = rot@v[:rows]
                if updates is not None:
                    expected[:roots] += updates
                self.host.rotate(v, rot, 512, updates)
                np.testing.assert_allclose(v[:roots], expected[:roots], atol=1.e-14, rtol=0.)
                np.testing.assert_array_equal(v[roots:], expected[roots:])
        v = old.copy()
        expected = v[:roots, :rows]@v
        self.host.rotate(v, v[:roots, :rows], 17)
        np.testing.assert_allclose(v[:roots], expected, atol=2.e-14, rtol=0.)

    def test_verification_panels(self):
        rng = np.random.default_rng(592)
        n, roots, shift = 32771, 5, -230.125
        old = basis(rng, roots, n)
        x = old.copy()
        # Deliberately nonsymmetric, so symmetrizing or transposing fails.
        images = shift*old+rng.standard_normal(old.shape)/np.sqrt(n)
        shifted = images-shift*old
        s, h = self.host.verify_project(x, images, shift, 512)
        np.testing.assert_array_equal(x, old)
        np.testing.assert_allclose(images, shifted, atol=2.e-15, rtol=0.)
        np.testing.assert_allclose(s, old@old.T, atol=2.e-14, rtol=0.)
        np.testing.assert_allclose(h, old@shifted.T, atol=2.e-14, rtol=0.)
        images.setflags(write=False)
        rot = basis(rng, roots, roots).T
        e = np.linspace(-0.5, 0.125, roots)
        z = rot@old
        residual = rot@shifted-e[:, None]*z
        norms, metric = self.host.verify_rotate(x, images, rot, e, 512)
        np.testing.assert_allclose(x, z, atol=1.e-15, rtol=0.)
        np.testing.assert_allclose(norms, np.sum(residual**2, axis=1), atol=3.e-14, rtol=0.)
        np.testing.assert_allclose(metric, z@z.T, atol=2.e-14, rtol=0.)

    def test_verification_small_residual(self):
        # The squared residual is too small to extract by subtracting
        # projected norms. Keep the explicit residual of a degenerate pair.
        roots, n = 5, 599
        x = np.eye(roots, n)
        e = np.array([-.625, -.5, -.375, -.25, -.25])
        images = (e[:, None]-230.)*x
        images[:, -roots:] = np.eye(roots)*4.e-10
        self.host.verify_project(x, images, -230., 19)
        rot = np.eye(roots)
        rot[-2:, -2:] = [[.8, -.6], [.6, .8]]
        norms, metric = self.host.verify_rotate(x, images, rot, e, 19)
        np.testing.assert_allclose(np.sqrt(norms), 4.e-10, atol=1.e-24, rtol=0.)
        np.testing.assert_allclose(metric, np.eye(roots), atol=2.e-15, rtol=0.)

    def test_sector_overlap(self):
        rng = np.random.default_rng(126)
        n = 33041
        source, x = basis(rng, 3, n), basis(rng, 5, n)
        for sl in (slice(0, 0), slice(-131, None), slice(17, n-3), slice(14, n, 2)):
            val = self.host.sector_overlap(source, x, sl)
            np.testing.assert_allclose(val, source[:, sl]@x[:, sl].T, atol=2.e-15, rtol=0.)
        sectors = {(0, 0): slice(9), (1, 0): slice(9, 317), (2, 1): slice(317, n)}
        source[:, 9:] = basis(rng, 3, n-9)
        overlap = np.array([[1., 0., 0.], [0., .8, -.6], [0., .6, .8]])
        x = overlap@source
        e = np.array([-230., -229., -229.])
        args = (sectors, source, x, overlap, e, e+1., 1.e-9)
        new = decomposition(*args, host_kernels=self.host)
        for actual, expected in zip(new, decomposition(*args)):
            self.assertEqual(actual["reference"], expected["reference"])
            for key, val in actual["sectors_Eh"].items():
                self.assertAlmostEqual(val, expected["sectors_Eh"][key], delta=1.e-14)

    def test_verification_buffers(self):
        v, rot = np.ones((4, 31)), np.eye(4)
        with self.assertRaises(ValueError):
            self.host.rotate(v, rot, 9, v)
        with self.assertRaises(ValueError):
            self.host.rotate(v, np.eye(4, 5), 9)
        with self.assertRaises(ValueError):
            self.host.rotate(v, rot, 9, np.empty((4, 62))[:, ::2])
        with self.assertRaises(ValueError):
            self.host.verify_project(v, v, 0., 9)
        with self.assertRaises(ValueError):
            self.host.verify_rotate(v, v.copy(), rot, np.zeros(3), 9)
        with self.assertRaises(ValueError):
            self.host.sector_overlap(v, np.ones((3, 33)), slice(None))
        np.testing.assert_array_equal(v, 1.)

    def test_residual(self):
        rng = np.random.default_rng(109)
        shift = -231.7
        for n, rows, roots, tile in ((31, 4, 1, 1), (512, 8, 2, 127),
                                     (1025, 10, 7, 512), (32771, 20, 4, 2048)):
            for restart in (False, True):
                with self.subTest(n=n, restart=restart):
                    v = basis(rng, rows+roots, n)
                    h = rng.standard_normal((rows, n))/np.sqrt(n)
                    rot = np.linalg.qr(rng.standard_normal((rows, roots)))[0].T
                    w = np.linspace(-0.5, 0.2, roots)
                    diag = rng.uniform(shift-1., shift+1., 2*n)[::-2]
                    x, y = rot@v[:rows], rot@h
                    res = y-w[:, None]*x
                    z = res/np.minimum((w+shift)[:, None]-diag, -0.07)
                    old, images = (x, y) if restart else (v[:rows], h)
                    width = len(old)
                    want_v, want_h = v.copy(), h.copy()
                    want_v[:width], want_h[:width] = old, images
                    want_v[width:width+roots] = z
                    trial = v[width:width+roots]
                    err, b, c = self.host.residual(v[:rows], h, rot, w, shift, diag, trial,
                                                   restart, tile)
                    for actual, expected in ((v, want_v), (h, want_h), (b, z@old.T),
                                             (c, z@images.T), (err, np.linalg.norm(res, axis=1))):
                        np.testing.assert_allclose(actual, expected, atol=8.e-14, rtol=1.e-14)

    def test_expand(self):
        rng = np.random.default_rng(173)
        n, rows = 23957, 10
        old = basis(rng, rows, n)
        h = rng.standard_normal(old.shape)/np.sqrt(n)
        # The raw projector need not be symmetric in a mixed iteration.
        p = old@h.T
        active = np.array([1, 2, 4])
        for inplace, reproject, duplicate in ((True, False, False), (False, True, False),
                                              (True, True, True)):
            with self.subTest(inplace=inplace, reproject=reproject, duplicate=duplicate):
                v = np.empty((rows+5, n))
                v[:rows] = old
                z = v[rows:] if inplace else np.empty((5, n))
                z[:] = rng.standard_normal(z.shape)/np.sqrt(n)
                if duplicate:
                    z[4] = z[2]
                b = z@old.T
                if reproject:
                    b[2, 0] += 1.e-5
                projected = z[active]-(z[active]@old.T)@old
                cross = self.host.expand(v, z, b, z@h.T, p, active, 4096)
                rank = len(active)-int(duplicate)
                self.assertEqual(cross.shape, (rank, rows))
                q = v[rows:rows+rank]
                np.testing.assert_array_equal(v[:rows], old)
                np.testing.assert_allclose(q@old.T, 0., atol=5.e-14)
                np.testing.assert_allclose(q@q.T, np.eye(rank), atol=5.e-14, rtol=0.)
                np.testing.assert_allclose(cross, q@h.T, atol=5.e-14, rtol=0.)
                np.testing.assert_allclose((projected@q.T)@q, projected, atol=5.e-14, rtol=0.)

    def test_compressed_images(self):
        rng = np.random.default_rng(118)
        n, rows, roots = 32771, 20, 5
        shift, constant = -230.31, -228.8
        v = basis(rng, rows, n)
        diag = rng.uniform(shift, shift+5., n)
        for reduced in (False, True):
            image = (diag-constant)*v[roots:] if reduced else diag*v[roots:]
            if reduced:
                image = image.astype(np.float32)
            packed = np.empty_like(image, dtype=np.float32)
            for i, x in enumerate(v[roots:]):
                self.host.shift_pack(image[i], x, packed[i], shift, constant)
            expected = image+constant*v[roots:] if reduced else image
            np.testing.assert_array_equal(packed, (expected-shift*v[roots:]).astype(np.float32))
            p = self.host.projection32(v, packed, 2048)
            np.testing.assert_allclose(p, packed.astype(float)@v.T, atol=3.e-14, rtol=0.)

        # Rotate the image panel in place. Only the five target Ritz vectors
        # generate trials. Auxiliary rows round again, changing raw overlaps.
        old = v.copy()
        h = v[:roots]*(diag-shift)
        images = np.concatenate((h, packed))
        rot = basis(rng, 2*roots, rows)
        w = np.linspace(-.3, -.15, roots)
        x, y = rot@v, rot@images
        res = y[:roots]-w[:, None]*x[:roots]
        z = res/np.minimum((w+shift)[:, None]-diag, -0.07)
        y[roots:] = y[roots:].astype(np.float32)
        trial = v[len(rot):len(rot)+roots]
        err, b, c, extra = self.host.residual(v, h, rot, w, shift, diag, trial, True, 1024,
                                              tail=packed)
        for val, ref in ((v[:len(rot)], x), (h, y[:roots]), (packed[:roots], y[roots:]),
                         (trial, z), (b, z@x.T), (c, z@y.T), (extra, y[roots:]@x.T),
                         (err, np.linalg.norm(res, axis=1))):
            np.testing.assert_allclose(val, ref, atol=6.e-14, rtol=1.e-14)
        np.testing.assert_array_equal(v[len(rot)+roots:], old[len(rot)+roots:])
        self.assertGreater(np.max(abs(extra-(rot@images)[roots:]@x.T)), 1.e-12)

    def test_reject_unsafe_buffers(self):
        v = np.ones((8, 11))
        h = v.copy()
        shifted = v.ravel()[23:45].reshape(2, 11)
        with self.assertRaises(ValueError):
            self.host.residual(v, h, np.eye(2, 8), np.zeros(2), 0., v[0].copy(), shifted, True, 32)
        with self.assertRaises(ValueError):
            self.host.projection(v, v, 1, 4, 0., 16)
        with self.assertRaises(ValueError):
            self.host.projection(v.astype(np.float32), h, 1, 4, 0., 16)
        b = np.zeros((2, 2))
        for z, ids in ((v[2:4], [1, 0]), (shifted, [0, 1]), (v[2:4], [-1])):
            with self.assertRaises(ValueError):
                self.host.expand(v, z, b, b, np.eye(2), ids, 16)
        np.testing.assert_array_equal(v, h)
        with self.assertRaises(ArithmeticError):
            self.host.expand(v, np.zeros((2, 11)), b, b, np.eye(2), [0, 1], 16)

    def test_solver(self):
        op, h = small_problem()
        e, c = np.linalg.eigh(op.hpp)
        h32 = h.astype(np.float32)
        op.apply_approx = lambda x: (h32@x.astype(np.float32)).astype(float)
        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                results = [davidson(op, e[:2], c[:, :2], 6, verbose=False, chunk_bytes=512,
                                    source_policy="recompute", mixed=mixed, host_kernels=kind)
                           for kind in ("numpy", "openmp")]
                fast = results[1]
                self.assertEqual(fast["host_kernels"], "openmp")
                self.assertGreater(fast["restarts"], 0)
                self.assertLessEqual(max(fast["residual"]), 1.e-9)
                self.assertLess(fast["orthogonality"], 1.e-10)
                np.testing.assert_allclose(fast["energy_Eh"], np.linalg.eigvalsh(h)[:2],
                                           atol=1.e-11, rtol=0.)
                for key in ("energy_Eh", "plus_q_Eh", "cas_weight"):
                    np.testing.assert_allclose(fast[key], results[0][key], atol=2.e-9, rtol=0.)


class TestHostUnavailable(unittest.TestCase):
    def test_missing_library(self):
        path = str(Path(__file__).with_suffix(".missing"))
        with patch.dict(os.environ, BAGEL_CSF_HOST_LIBRARY=path), self.assertWarns(RuntimeWarning):
            self.assertIsNone(csf_host.load())


if __name__ == "__main__":
    unittest.main()
