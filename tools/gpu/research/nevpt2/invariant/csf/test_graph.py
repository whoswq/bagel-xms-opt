"""CSF ordering, sector restrictions and spin-free generator identities."""
from itertools import product
from pathlib import Path
import os
import struct
import unittest

import numpy as np
from scipy.sparse import csr_matrix, eye

if __package__:
    from .graph import Space, generator, generators, stack
else:
    from graph import Space, generator, generators, stack


def check_equal(test, a, b):
    test.assertEqual(a.shape, b.shape)
    diff = np.linalg.norm((a - b).data)
    test.assertLessEqual(diff, 1.0e-11 * max(1.0, np.linalg.norm(a.data), np.linalg.norm(b.data)))


class TestGraph(unittest.TestCase):
    def test_small_space(self):
        s = Space(2, 2)
        self.assertEqual(len(s), 3)
        e = stack(s).toarray().reshape(2, 2, 3, 3)
        np.testing.assert_array_equal(e[0, 0], np.diag([2, 0, 1]))
        np.testing.assert_allclose(e[0, 1], np.sqrt(2.0) * np.array([[0, 0, 1], [0, 0, 0], [0, 1, 0]]))
        np.testing.assert_array_equal(e[1, 0], e[0, 1].T)
        np.testing.assert_array_equal(e[0, 0] + e[1, 1], 2.0 * np.eye(3))
        self.assertEqual(generators(s, s, []).shape, (0, 3))
        self.assertEqual(stack(Space(3, 0)).nnz, 0)
        for args in ((12, 12, (0, 0, 2)), (4, 3), (1, 4), (3, 2, (4,))):
            with self.assertRaises(ValueError):
                Space(*args)
        with self.assertRaises(IndexError):
            generator(s, s, -1, 1)
        with self.assertRaises(ValueError):
            generator(s, Space(3, 2), 0, 1)

    def test_commutator(self):
        s = Space(4, 4)
        pairs = list(product(range(s.a), repeat=2))
        g = {ij: generator(s, s, *ij) for ij in pairs}
        for (i, j), (k, l) in product(pairs, repeat=2):
            lhs = g[i, j] @ g[k, l] - g[k, l] @ g[i, j]
            rhs = int(j == k) * g[i, l] - int(i == l) * g[k, j]
            check_equal(self, lhs, rhs)

    def test_restricted_graph(self):
        # Project by spatial occupation using diagonal generators only.
        # Check every allowed transition, including external ↔ external.
        a, n, total = 3, 6, 8
        full = Space(n, total)
        occ = np.stack([generator(full, full, i, i).diagonal() for i in range(a, n)], axis=1)
        sub = {}
        for tail in product(range(3), repeat=n - a):
            rows = np.where((occ == tail).all(axis=1))[0]
            if len(rows):
                s = Space(a, total - sum(tail), tail)
                self.assertEqual(len(s), len(rows))
                sub[tail] = s, rows
        for i, j in product(range(n), repeat=2):
            e = generator(full, full, i, j)
            for tail, (src, columns) in sub.items():
                target = tuple(t + (i == k) - (j == k) for k, t in enumerate(tail, a))
                if target in sub:
                    dst, rows = sub[target]
                    check_equal(self, generator(dst, src, i, j), e[rows][:, columns])
                if target != tail:
                    self.assertEqual(generator(src, src, i, j).nnz, 0)

    def test_two_holes(self):
        # 16 electrons on 12 active orbitals plus two fixed external sites.
        s, t, u = Space(12, 12, (2, 2)), Space(12, 13, (1, 2)), Space(12, 14, (1, 1))
        self.assertEqual([len(x) for x in (s, t, u)], [226512, 339768, 453024])
        for src, dst, p in ((s, t, 12), (t, u, 13)):
            e = generator(dst, src, 0, p)
            check_equal(self, e, generator(src, dst, p, 0).T)
            # The initial external site is doubly occupied.
            check_equal(self, e.T @ e, 2.0 * eye(len(src)) - generator(src, src, 0, 0))

    def test_local_tables(self):
        # Skip the first CSR in BGCSF01. Only the CSF generator rows are used.
        folder = Path(
            os.environ.get(
                "BAGEL_CSF_TABLES", Path(__file__).resolve().parents[6] / ".local/benchmarks/tables"
            )
        )
        count = 0
        for name in (
            "cas6.bgcsf",
            "cas6-8.bgcsf",
            "cas8.bgcsf",
            "cas10-10.bgcsf",
            "cas12-10.bgcsf",
            "cas12-12.bgcsf",
        ):
            path = folder / name
            if not path.is_file():
                continue
            with path.open("rb") as f:
                magic, a, na, nb, _, rows, nnz = struct.unpack("<8s6Q", f.read(56))
                self.assertEqual(magic, b"BGCSF01\n")
                f.seek(8 * rows, 1)
                f.seek(12 * struct.unpack("<Q", f.read(8))[0], 1)
                ptr = np.fromfile(f, "<u8", a * a * rows + 1)
                col = np.fromfile(f, "<u4", nnz)
                val = np.fromfile(f, "<f8", nnz)
                self.assertEqual(f.read(1), b"")
            space = Space(a, na + nb)
            self.assertEqual(len(space), rows)
            target = csr_matrix((val, col, ptr), shape=(a * a * rows, rows))
            for i, j in product(range(a), repeat=2):
                first = (i + a * j) * rows
                check_equal(self, generator(space, space, i, j), target[first : first + rows])
            count += 1
        if not count:
            self.skipTest("no local BGCSF01 tables")


if __name__ == "__main__":
    unittest.main()
