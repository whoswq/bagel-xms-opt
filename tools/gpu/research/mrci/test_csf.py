# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure CSF checks for the reduced generators and ordered-slot Hamiltonian."""

from itertools import product
import os
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import eye

from .csf_graph import Coupling
from .csf_solve import capacity, davidson, solve
from tools.gpu.research.nevpt2.invariant.csf.graph import Space, generator


def full_graph(h1, df, enuc, nclosed, nfrozen, nact, nelec_active):
    """Build the restricted Hamiltonian from an unrestricted singlet CSF graph.

    Keep every intermediate path in B_L squared. In particular, two generator
    actions can connect retained CSFs via a state outside the RAS boundary.
    """
    n = len(h1)
    space = Space(n, 2*nclosed+nelec_active)
    e = {(i, j): generator(space, space, i, j)
         for i, j in product(range(n), repeat=2)}
    occ = np.stack([e[i, i].diagonal() for i in range(n)], axis=1)
    holes = 2*nclosed-occ[:, :nclosed].sum(axis=1)
    particles = occ[:, nclosed+nact:].sum(axis=1)
    frozen = np.all(occ[:, :nfrozen] == 2, axis=1)
    keep = np.flatnonzero(frozen & (holes <= 2) & (particles <= 2))
    cas = np.flatnonzero((holes[keep] == 0) & (particles[keep] == 0))

    def lift(b):
        return sum(b[i, j]*op for (i, j), op in e.items())

    h = enuc*eye(len(space), format="csr")+lift(h1)
    for b in df:
        op = lift(b)
        h += 0.5*(op@op-lift(b@b))
    return h[keep][:, keep].toarray(), cas


def random_problem(nfrozen, nclosed=2, nact=2, nelec_active=2):
    """Six spatial orbitals in the original MO order."""
    rng = np.random.default_rng(31219)
    h = rng.standard_normal((6, 6))
    b = rng.standard_normal((5, 6, 6))
    return (0.3*(h+h.T), 0.09*(b+b.transpose(0, 2, 1)), 0.413,
            nclosed, nfrozen, nact, nelec_active)


class TestCoupling(unittest.TestCase):
    def test_sparse_spin_product(self):
        from .csf import _coupling, _spin_product
        graph = Coupling(4, 4)
        rng = np.random.default_rng(726)
        # Include both orientations, unequal spin dimensions, a two-slot
        # generator and a tie at the switch between factorized and collapsed.
        for sector, ops in [((1, 1), ("aa", "aa")), ((2, 1), ("va", "aa")),
                            ((2, 2), ("aa", "av")), ((1, 1), ("ac", "ca")),
                            ((1, 1), ("va", "ac")), ((2, 2), ("av", "cv"))]:
            direct = _coupling(graph, sector, ops)[-1]
            stacked = _coupling(graph, sector, ops, sparse=True)[-1]
            pairs = len(direct[0])*len(direct[1])
            for size in (1, pairs):
                with self.subTest(sector=sector, ops=ops, size=size):
                    g = rng.standard_normal((pairs, size)).T
                    expected, panel = _spin_product(direct, g)
                    actual, other = _spin_product(stacked, g)
                    np.testing.assert_array_equal(other, panel)
                    np.testing.assert_allclose(actual, expected, atol=5.e-13, rtol=0.)

    def test_four_slots(self):
        # All six sites are explicit in this graph. Fixed occupations are
        # selected after evaluating the generator, independently of Coupling.
        op = Coupling(2, 2)
        space = Space(6, 6)
        e = {(i, j): generator(space, space, i, j)
             for i, j in product(range(6), repeat=2)}
        occ = np.stack([e[i, i].diagonal() for i in range(6)], axis=1)
        blocks = {}
        for h, p in product(range(3), repeat=2):
            fixed = [1]*h+[2]*(2-h)+[1]*p+[0]*(2-p)
            rows = np.flatnonzero(np.all(occ[:, 2:] == fixed, axis=1))
            blocks[h, p] = rows
            self.assertEqual(op.size(h, p), len(rows))
            np.testing.assert_array_equal(op.occupations(h, p), occ[rows, :2])
        for (h, p), rows in blocks.items():
            active = op.active(h, p)
            for i, j in product(range(2), repeat=2):
                expected = e[i, j][rows][:, rows].toarray()
                np.testing.assert_allclose(active[i, j], expected, atol=2.e-13, rtol=0.)
            for kind in ('h', 'p', 'hp'):
                left = h+('h' in kind), p+('p' in kind)
                if left not in blocks:
                    continue
                add = op.create(h, p, kind)
                for t in range(1 if kind == 'hp' else 2):
                    i = t if kind == 'h' else 4+p
                    j = t if kind == 'p' else 2+h
                    expected = e[i, j][blocks[left]][:, rows].toarray()
                    actual = add if kind == 'hp' else add[t]
                    np.testing.assert_allclose(actual, expected, atol=2.e-13, rtol=0.)

    def test_ordered_slots(self):
        # The particle-first path inserts a hole before existing particles.
        # [E_at, E_ui] = delta_tu E_ai checks both its sign and normalization.
        a = 4
        op = Coupling(a, a)
        for h, p in product(range(2), repeat=2):
            hp = op.create(h, p, 'hp')
            ch = op.create(h, p, 'h')
            cp = op.create(h, p, 'p')
            after_h = op.create(h+1, p, 'p')
            after_p = op.create(h, p+1, 'h')
            for t, u in product(range(a), repeat=2):
                diff = after_h[t]@ch[u]-after_p[u]@cp[t]
                np.testing.assert_allclose(diff, (t == u)*hp, atol=2.e-13, rtol=0.)
        for kind in ('h', 'p'):
            swap = op.swap(2, 2, kind)
            np.testing.assert_allclose(swap, swap.T, atol=2.e-13, rtol=0.)
            np.testing.assert_allclose(swap@swap, np.eye(op.size(2, 2)), atol=2.e-13, rtol=0.)

    def test_full_graph(self):
        from .csf import Hamiltonian
        for args in (random_problem(0), random_problem(1), random_problem(0, 1, 3, 4)):
            with self.subTest(partition=args[3:]):
                exact, cas = full_graph(*args)
                op = Hamiltonian(*args, xp=np)
                self.assertEqual(op.dim, len(exact))
                self.assertEqual(op.cas, len(cas))
                h = np.column_stack([op.apply(x) for x in np.eye(op.dim)])
                np.testing.assert_allclose(h, h.T, atol=2.e-11, rtol=0.)
                np.testing.assert_allclose(op.diag, np.diag(h), atol=2.e-11, rtol=0.)
                np.testing.assert_allclose(np.linalg.eigvalsh(h), np.linalg.eigvalsh(exact),
                                           atol=2.e-10, rtol=0.)
                # External spin couplings may differ by a unitary transform.
                # CAS ordering is fixed, so compare the projected moments too.
                left = np.eye(op.dim)[:, :op.cas]
                right = np.eye(len(exact))[:, cas]
                for _ in range(3):
                    left = h@left
                    right = exact@right
                    np.testing.assert_allclose(left[:op.cas], right[cas],
                                               atol=2.e-10, rtol=2.e-12)

    def test_split_contractions(self):
        # Tiny full-graph tests materialize dense blocks. Use a spectator
        # and rectangular spin factors to exercise the two factored paths
        # without ever allocating the large four-index spin-orbital matrix.
        from .csf import Block, Channel, Pair
        rng = np.random.default_rng(73)
        pairs = Pair(3, 1, 0, np), Pair(72, 1, 0, np)
        for m, n, mode in ((43, 32, "spin_first"), (32, 43, "space_first")):
            size = 3*72
            src = Channel((1, 1), pairs, np.eye(m), slice(0, size*m))
            dst = Channel((1, 1), pairs, np.eye(n), slice(size*m, size*(m+n)))
            block = Block(src, dst, (1, 0))
            g = rng.standard_normal((72, 72, 5))
            s = rng.standard_normal((5, n, m))
            x = rng.standard_normal(size*(m+n))
            y = np.zeros_like(x)
            block.add(g, s, np, np.zeros_like(x))
            self.assertEqual(block.terms[0][0], mode)
            block.apply(x, y)
            expected = np.einsum("cir,ijk,ksr->cjs", src.view(x), g, s, optimize=True)
            np.testing.assert_allclose(dst.view(y), expected, rtol=1.e-12, atol=2.e-11)


class TestDavidson(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_device(self):
        import cupy as cp
        from .csf import Hamiltonian
        for frozen in (0, 1):
            args = random_problem(frozen)
            cpu = Hamiltonian(*args)
            gpu = Hamiltonian(*args, xp=cp)
            x = np.random.default_rng(1825).normal(size=cpu.dim)
            np.testing.assert_allclose(gpu.diag.get(), cpu.diag, atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(gpu.apply(cp.asarray(x)).get(), cpu.apply(x),
                                       atol=1.e-12, rtol=0.)

    def test_dyall_identity(self):
        # One correlated closed and one virtual orbital are already
        # semicanonical. Separate them from the CAS to preserve all matches.
        args = random_problem(1, 2, 3, 4)
        args[0][:2, :2] -= 12*np.eye(2)
        args[0][-1, -1] += 10.
        h, cas = full_graph(*args)
        e, ci = np.linalg.eigh(h[np.ix_(cas, cas)])
        keys = ("h1", "df", "enuc", "nclosed", "nfrozen", "nact", "nelec_active")
        data = dict(zip(keys, args), e_cas=e[:2], ci=ci[:, :2])
        result = solve(data, backend="cpu", verbose=False, check_dyall=True)
        for root in result["dyall"]["roots"]:
            self.assertGreater(root["weight"], 0.9)
            self.assertLess(abs(root["totals"]["error"]), 1.e-9)
            self.assertAlmostEqual(root["reference"]+root["totals"]["mrci"], root["energy"], 9)

    def test_restart(self):
        args = random_problem(0)
        h, cas = full_graph(*args)
        e, ci = np.linalg.eigh(h[np.ix_(cas, cas)])
        keys = ("h1", "df", "enuc", "nclosed", "nfrozen", "nact", "nelec_active")
        data = dict(zip(keys, args), e_cas=e, ci=ci)
        result = solve(data, backend="cpu", max_space=22, verbose=False)
        self.assertGreater(result["restarts"], 0)
        self.assertEqual(result["csfs"], len(h))
        self.assertLessEqual(max(result["residual"]), 1.e-9)
        np.testing.assert_allclose(result["energy_Eh"], np.linalg.eigvalsh(h)[:len(e)],
                                   rtol=0., atol=2.e-11)
        with self.assertRaises(MemoryError):
            capacity(len(h), len(e), 1024, 22)

    def test_reference_rotation(self):
        # Two degenerate CAS states have different external couplings. Rotate
        # the reference frame without changing either physical eigenvalue.
        h = np.array([[0., 0., 0.1, 0.], [0., 0., 0., 0.2],
                      [0.1, 0., 1., 0.], [0., 0.2, 0., 1.4]])
        op = SimpleNamespace(xp=np, cas=2, dim=4, diag=h.diagonal(), apply=lambda x: h@x,
                             sectors={(0, 0): slice(2), (1, 1): slice(2, 4)})
        for ci in (np.eye(2), np.array([[0.6, -0.8], [0.8, 0.6]])):
            result = davidson(op, np.zeros(2), ci, verbose=False)
            np.testing.assert_allclose(result["energy_Eh"], np.linalg.eigvalsh(h)[:2],
                                       rtol=0., atol=2.e-13)
            for row in result["correlation"]:
                self.assertEqual(row["reference"], [0, 1])
                self.assertLess(row["closure_Eh"], 1.e-13)


if __name__ == "__main__":
    unittest.main()
