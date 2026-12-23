"""Independent dense CSF projection and response checks. Set BAGEL_TEST_CUDA=1 on a locked card."""
import os
import unittest
import warnings

import numpy as np

if __package__:
    from . import graph, integrals, response
else:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from csf import graph, integrals, response


def dense(b, h, a, offset, order, eta, s):
    """Independent SVD basis, then diagonalize the entire projected superoperator."""
    m, nf = len(a), len(offset)
    width = m * nf
    k = order * width
    abar = np.kron(np.eye(nf), a)
    z = [b]
    for _ in range(1, order):
        z.append(h @ z[-1] - z[-1] @ abar)
    q, _, _ = np.linalg.svd(np.vstack((np.hstack(z), eta * np.eye(k))), full_matrices=False)
    y, tail = q[: len(b)], q[len(b) :]
    d = y.T @ h @ y + tail.T @ np.kron(np.eye(order), abar) @ tail
    drive = y.T @ b
    op = np.kron(d, np.eye(width)) + np.kron(np.eye(k), np.kron(offset, np.eye(m)) - abar)
    x, u = np.linalg.eigh(op)
    v = u.T @ drive.ravel()
    decay = np.exp(-s * x * x)
    t = np.divide(np.expm1(-s * x * x) * v, x, out=np.zeros_like(x), where=x != 0.0)
    amp = y @ (u @ t).reshape(k, width)
    corr = b.reshape(-1, m).T @ amp.reshape(-1, m)
    return dict(
        correction=0.5 * (corr + corr.T),
        amplitudes=amp,
        diagnostics=np.array([v @ v, (v * v) @ decay, t @ t]),
    )


def fixture(far=False):
    rng = np.random.default_rng(719)

    def sym(n):
        x = rng.normal(size=(n, n))
        return (x + x.T) * 0.015

    def row():
        return rng.normal(size=(29, 6)) * 0.03, sym(29), sym(2), sym(3)

    b, h, a, offset = row()
    if far:
        h += 2.0 * np.eye(len(h))
    return (b, h, a, offset), row()


def moments(b, h, e, order):
    z = b
    result = []
    roots = np.tile(e, b.shape[1] // len(e))
    for _ in range(2 * order):
        result.append(b.T @ z)
        z = h @ z - z * roots
    return np.stack(result)


class Response(unittest.TestCase):
    def test_schedule(self):
        for name, single in (("balanced", 3), ("extended", 6)):
            schedule = [response.orders(name, nh, nv) for nh in range(3) for nv in range(3) if nh + nv]
            self.assertEqual(schedule, [3, 3, single, 5, 6, 4, 6, 0])
        with self.assertRaises(ValueError):
            response.orders("bad", 0, 1)

    def test_svd_and_finite_difference(self):
        for far in (False, True):
            args, tangent = fixture(far)
            b, h, a, offset = args
            db, dh, da, doffset = tangent
            params = dict(order=3, eta=1.0e-6, s=100.0)
            got = response.project(
                b, lambda x: h @ x, a, offset, **params, tangent=(db, lambda x: dh @ x, da, doffset)
            )
            expected = dense(*args, **params)
            for key in expected:
                np.testing.assert_allclose(got[key], expected[key], rtol=0.0, atol=2.0e-12)

            def sample(t):
                return dense(*(x + t * y for x, y in zip(args, tangent)), **params)

            step = 2.0e-4
            mm, lo, hi, pp = (sample(step * i) for i in (-2, -1, 1, 2))
            for key in ("correction", "amplitudes"):
                fd = (mm[key] - pp[key] + 8 * (hi[key] - lo[key])) / (12 * step)
                self.assertLess(np.linalg.norm(got["d" + key] - fd), 1.0e-8)

    def test_moment_equivalence(self):
        (b, h, a, f), _ = fixture()
        e, offset = np.diag(a), np.diag(f)
        mom = moments(b, h, e, 3)
        copy = mom.copy()
        corr, diag, rcond = response.pencil(mom, e, offset, 3, 1.0e-6, 100.0)
        qr = response.project(b, h, e, offset, 3)
        self.assertGreaterEqual(rcond, 1.0e-13)
        np.testing.assert_array_equal(copy, mom)
        np.testing.assert_allclose(qr["correction"], corr, rtol=0.0, atol=1.0e-12)
        np.testing.assert_allclose(qr["diagnostics"], diag, rtol=0.0, atol=1.0e-11)

    def test_raw_pencil_amplitudes(self):
        for far in (False, True):
            (b, h, a, f), _ = fixture(far)
            e, offset = np.diag(a), np.diag(f)
            for order in (1, 3):
                mom = moments(b, h, e, order)
                args = (mom, e, offset, order, 1.0e-6, 100.0)
                result = response.pencil_amplitudes(*args)
                self.assertEqual(set(result), {"correction", "coefficients"})
                c = result["coefficients"]
                self.assertEqual(c.shape, (order * b.shape[1], b.shape[1]))
                z = [b]
                for _ in range(1, order):
                    z.append(h @ z[-1] - z[-1] * np.tile(e, len(offset)))
                qr = response.project(b, h, e, offset, order)
                self.assertLess(np.linalg.norm(np.hstack(z) @ c - qr["amplitudes"]), 1.0e-11)
                self.assertLess(np.linalg.norm(result["correction"] - qr["correction"]), 1.0e-11)
                direction = response.pencil_direction(*args, np.zeros_like(mom), a, f)
                np.testing.assert_array_equal(direction["coefficients"], c)

    def test_streamed_derivative(self):
        for far in (False, True):
            (b, h, a, f), tangent = fixture(far)
            db, dh, da, doffset = tangent
            e, offset = np.diag(a), np.diag(f)
            abar = np.kron(np.eye(len(offset)), np.diag(e))
            dbar = np.kron(np.eye(len(offset)), da)
            z, dz = [b], [db]
            for i in range(5):
                z.append(h @ z[i] - z[i] @ abar)
                dz.append(h @ dz[i] + dh @ z[i] - dz[i] @ abar - z[i] @ dbar)
            moment = [b.T @ x for x in z]
            derivative = [db.T @ x + b.T @ y for x, y in zip(z, dz)]
            result = response.pencil_direction(moment, e, offset, 3, 1.0e-6, 100.0, derivative, da, doffset)
            qr = response.project(b, h, e, offset, 3, tangent=tangent)
            coeff = result["coefficients"]
            result["amplitudes"] = np.hstack(z[:3]) @ coeff
            result["damplitudes"] = np.hstack(dz[:3]) @ coeff + np.hstack(z[:3]) @ result["dcoefficients"]
            for key in qr:
                self.assertLess(np.linalg.norm(qr[key] - result[key]), 1.0e-11)

    def test_repeated_resonant_nodes(self):
        # At L=0 the first divided difference equals s, including between
        # exactly repeated roots. No eigenvector derivatives are needed.
        b = np.eye(4)
        z = np.zeros_like(b)
        e = np.zeros(2)
        da = np.array([[0.0, 1.0], [1.0, 0.0]])
        doffset = np.diag([-1.0, 1.0])
        eta = 0.125
        got = response.project(b, z, e, e, 1, eta=eta, tangent=(z, z, da, doffset))
        k = 1.0 / (1.0 + eta**2)
        expected = 100.0 * k * (k * np.kron(np.eye(2), da) - np.kron(doffset, np.eye(2)))
        np.testing.assert_allclose(got["damplitudes"], expected, rtol=0.0, atol=1.0e-12)
        np.testing.assert_allclose(got["dcorrection"], 200.0 * k * k * da, rtol=0.0, atol=1.0e-12)
        np.testing.assert_array_equal(got["correction"], np.zeros_like(da))

    def test_rank_and_protection(self):
        (b, h, a, f), _ = fixture()
        b[:] = b[:, :1]
        e, off = np.diag(a), np.diag(f)
        with self.assertRaises(np.linalg.LinAlgError):
            response.pencil(moments(b, h, e, 3), e, off, 3, 1.0e-10, 100.0)
        result = response.project(b, h, e, off, 3, eta=1.0e-10)
        self.assertTrue(np.isfinite(result["amplitudes"]).all())
        with self.assertRaises(MemoryError):
            response.project(b, h, e, off, 3, max_mib=1.0e-6)
        with self.assertRaises(MemoryError):
            response.pencil(moments(b, h, e, 3), e, off, 3, 1.0e-6, 100.0, max_mib=1.0e-6)
        with self.assertRaises(ValueError):
            response.project(b, h, e, off, 3, eta=0.0)
        with self.assertRaises(ValueError):
            response.pencil(np.full((6, 6, 6), np.nan), e, off, 3, 1.0e-6, 100.0)

    def test_physical_pair(self):
        rng = np.random.default_rng(307)
        n, m, a = 4, 2, 4
        for ne in (2, 6):
            space = graph.Space(a, ne, (1, 1))
            d = len(space)
            x, y = rng.normal(size=(2, n * d, n * m))
            project = lambda b: response.physical_pair(b, space)
            px, py = project(x), project(y)
            np.testing.assert_allclose(project(px), px, rtol=0.0, atol=1.0e-15)
            self.assertLess(abs(np.vdot(px, y) - np.vdot(x, py)), 1.0e-12)
            # Compute the inverse hop explicitly in the opposite direction.
            tail = graph.Space(a, ne, (0, 2))
            hop = graph.generator(tail, space, a + 1, a)
            swap = np.eye(d) - (hop.T @ hop).toarray()
            ordered = px.reshape(n, d, n, m)
            reverse = np.einsum("ij,bjam->aibm", swap, ordered)
            np.testing.assert_allclose(ordered, -reverse, rtol=0.0, atol=2.0e-15)

    def test_closed_pair_tangent(self):
        rng = np.random.default_rng(117)
        p, v, a = 2, 3, 1
        o, n = p + a, p + a + v
        g, dg = rng.normal(size=(2, v, p, v, p)) * 0.03
        dc, dv = rng.normal(size=(p, p)) * 0.01, rng.normal(size=(v, v)) * 0.01
        dc, dv = dc + dc.T, dv + dv.T
        closed = np.array([-0.1, 0.0])
        eris = np.zeros((n, o, n, o))
        eris[o:, :p, o:, :p] = g
        for shift in (0.0, 1.0):
            virtual = np.array([0.0, 0.02, 0.2]) + shift
            data = response.pair_direction(g, closed, virtual, dg, dc, dv)
            k, stats = integrals.pair(eris, np.r_[closed, 0.0, virtual], p, a, 1, 100.0, np, 8.0)
            self.assertAlmostEqual(data["correction"], k[0, 0], places=13)
            self.assertAlmostEqual(data["norm2"], stats[2], places=13)

            def sample(t):
                # Independently diagonalize the full two-excitation Fock sum.
                one = np.kron(np.diag(virtual) + t * dv, np.eye(p)) - np.kron(
                    np.eye(v), np.diag(closed) + t * dc
                )
                x, u = np.linalg.eigh(np.kron(one, np.eye(v * p)) + np.kron(np.eye(v * p), one))
                f = np.divide(np.expm1(-100.0 * x * x), x, out=np.zeros_like(x), where=x != 0.0)
                source = g + t * dg
                amp = (u @ (f * (u.T @ source.ravel()))).reshape(source.shape)
                weighted = 2 * amp - amp.swapaxes(0, 2)
                return amp, np.sum(source * weighted), np.sum(amp * weighted)

            step = 3.0e-6
            plus, minus = sample(step), sample(-step)
            dt, dk, dn = ((x - y) / (2 * step) for x, y in zip(plus, minus))
            self.assertLess(np.linalg.norm(dt - data["damplitudes"]), 1.0e-8)
            self.assertLess(abs(dk - data["dcorrection"]), 1.0e-9)
            self.assertLess(abs(dn - 2 * data["cross"]), 1.0e-8)

    def test_triples_against_explicit_spin_coupling(self):
        # Expand only for this independent check. D and E each move an
        # electron between the closed and virtual slots. The active space
        # and the remaining spectator have already coupled to a singlet.
        rng = np.random.default_rng(317)
        a, p, v = 4, 3, 4
        for nh, nv in ((1, 2), (2, 1)):
            ne = 4 + nh - nv
            full = graph.Space(a, ne, (1, 1, 1))

            def transfer(tail, i, j):
                src = graph.Space(a, ne, tail)
                return graph.generator(full, src, a + i, a + j).toarray()

            if nh == 1:
                d, e = transfer((2, 0, 1), 1, 0), transfer((2, 1, 0), 2, 0)
                i, j = 1, 2
            else:
                d, e = transfer((2, 1, 0), 2, 0), transfer((1, 2, 0), 2, 1)
                i, j = 0, 1
            u = np.stack(((d + e) / np.sqrt(2.0), (d - e) / np.sqrt(6.0)), axis=1)
            flat = u.reshape(len(full), -1)
            np.testing.assert_allclose(flat.T @ flat, np.eye(flat.shape[1]), atol=1.0e-14, rtol=0.0)
            x = rng.normal(size=(2, v if nh == 1 else p, v, d.shape[1], p, 2))
            px = response.physical_triple(x, nh, nv)
            np.testing.assert_array_equal(response.physical_triple(px, nh, nv), px)
            # Use a GUGA hop on the two equal-type slots to implement their
            # spin exchange explicitly, without assuming a diagonal basis.
            tail = [1, 1, 1]
            tail[i], tail[j] = 2, 0
            hop = graph.generator(graph.Space(a, ne, tail), full, a + i, a + j)
            parity = (hop.T @ hop).toarray() - np.eye(len(full))
            w = np.einsum("icd,cabdfm->abifm", u, x)
            reverse = w.swapaxes(0, 1 if nv == 2 else 3)
            expected = 0.5 * (w + np.einsum("ij,abjfm->abifm", parity, reverse))
            np.testing.assert_allclose(
                np.einsum("icd,cabdfm->abifm", u, px), expected, rtol=0.0, atol=3.0e-15
            )

    def test_normalized_graph(self):
        from scipy.linalg import expm

        rng = np.random.default_rng(118)
        h = np.diag([-0.3, 0.7, 0.9])
        dh = rng.normal(size=h.shape)
        dh += dh.T
        x = np.vstack((np.eye(3), rng.normal(size=(12, 3)) * 0.12))
        dx = rng.normal(size=x.shape) * 0.03
        gamma = rng.normal(size=(len(x), len(x))) * 0.05
        gamma -= gamma.T
        cross = x.T @ (dx + gamma @ x)
        result = response.observables(h, dh, x.T @ x, cross)

        def states(t):
            left, _, right = np.linalg.svd(expm(t * gamma) @ (x + t * dx), full_matrices=False)
            e, u = np.linalg.eigh(h + t * dh)
            return e, left @ right @ (u * np.sign(u.diagonal()))

        step = 2.0e-6
        ep, plus = states(step)
        em, minus = states(-step)
        fd = states(0.0)[1].T @ ((plus - minus) / (2 * step))
        self.assertLess(np.linalg.norm(result["gradients"] - (ep - em) / (2 * step)), 1.0e-8)
        self.assertLess(np.linalg.norm(result["nac"] - fd), 1.0e-8)
        h[1, 1] = h[0, 0]
        out = response.observables(h, dh, x.T @ x, cross)
        self.assertTrue(np.isnan(out["nac"][0, 1]))
        self.assertTrue(np.isnan(out["gradients"][:2]).all())
        self.assertTrue(np.isfinite(out["numerator"]).all())
        self.assertTrue(np.isfinite(out["gradients"][2]))

    @unittest.skipUnless(os.getenv("BAGEL_TEST_CUDA") == "1", "requires a locked CUDA device")
    def test_device(self):
        import cupy as cp

        def compare(cpu, gpu):
            for key in cpu:
                if key != "rcond":
                    x, y = cpu[key], cp.asnumpy(gpu[key])
                    scale = max(1.0, np.linalg.norm(x), np.linalg.norm(y))
                    self.assertLessEqual(np.linalg.norm(x - y), 1.0e-11 * scale, key)

        args, tangent = fixture()
        cpu = response.project(*args, order=3, tangent=tangent)
        gpu = response.project(
            *map(cp.asarray, args), order=3, tangent=tuple(map(cp.asarray, tangent)), xp=cp
        )
        compare(cpu, gpu)
        (b, h, a, f) = args
        e, off = np.diag(a), np.diag(f)
        mom = moments(b, h, e, 3)
        reference = response.pencil(mom, e, off, 3, 1.0e-6, 100.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            device = response.pencil(cp.asarray(mom), e, off, 3, 1.0e-6, 100.0, xp=cp)
        for x, y in zip(reference[:2], device[:2]):
            np.testing.assert_allclose(x, cp.asnumpy(y), rtol=0.0, atol=1.0e-10)
        rng = np.random.default_rng(209)
        dm = rng.normal(size=mom.shape) * 1.0e-9
        params = (mom, e, off, 3, 1.0e-6, 100.0, dm, tangent[2], tangent[3])
        compare(response.pencil_direction(*params), response.pencil_direction(*params, xp=cp))
        compare(response.pencil_amplitudes(*params[:6]), response.pencil_amplitudes(*params[:6], xp=cp))
        pair = (rng.normal(size=(3, 2, 3, 2)), e, off, rng.normal(size=(3, 2, 3, 2)), tangent[2], tangent[3])
        compare(response.pair_direction(*pair), response.pair_direction(*pair, xp=cp))
        space = graph.Space(4, 2, (1, 1))
        x = rng.normal(size=(3 * len(space), 6))
        np.testing.assert_array_equal(
            response.physical_pair(x, space), cp.asnumpy(response.physical_pair(x, space, xp=cp))
        )
        x = rng.normal(size=(2, 3, 4, 5, 3, 2))
        np.testing.assert_array_equal(
            response.physical_triple(x, 2, 1), cp.asnumpy(response.physical_triple(x, 2, 1, xp=cp))
        )


if __name__ == "__main__":
    unittest.main()
