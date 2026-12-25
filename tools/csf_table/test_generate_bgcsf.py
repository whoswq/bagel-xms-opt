"""Small full-CAS references using explicit spin-orbital Slater determinants."""
from bisect import bisect_left
from contextlib import redirect_stderr
from io import StringIO
from itertools import combinations
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.csf_table.generate_bgcsf import build_operators, main


def determinants(n, na, nb):
    def strings(start, count):
        if not 0 <= count <= n:
            return []
        return sorted(combinations(range(start, start + n), count), key=lambda x: x[::-1])

    return [alpha + beta for alpha in strings(0, na) for beta in strings(n, nb)]


def one_body(source, target, terms):
    """Build a sum of a†_p a_q by removing and reinserting orbital labels."""
    index = {det: i for i, det in enumerate(target)}
    result = np.zeros((len(target), len(source)))
    for p, q in terms:
        for j, det in enumerate(source):
            if q not in det or (p != q and p in det):
                continue
            k = det.index(q)
            hole = det[:k] + det[k+1:]
            l = bisect_left(hole, p)
            dest = hole[:l] + (p,) + hole[l:]
            result[index[dest], j] += (-1) ** (k + l)
    return result


class TestTables(unittest.TestCase):
    def test_highest_weight_and_excitation_order(self):
        for n, na, nb in [(3, 1, 0), (3, 2, 1), (4, 2, 2), (5, 2, 1), (5, 3, 2), (4, 4, 3)]:
            with self.subTest(norb=n, nalpha=na, nbeta=nb):
                projection, operators = build_operators(n, na, nb)
                det = determinants(n, na, nb)
                raised = determinants(n, na+1, nb-1)
                u = projection.toarray().T
                ncsf = len(det) - len(raised)
                self.assertEqual(u.shape, (len(det), ncsf))
                np.testing.assert_allclose(u.T @ u, np.eye(ncsf), rtol=0, atol=2e-15)
                # M_S is fixed by the occupations. S_+ U = 0 excludes higher spins.
                plus = one_body(det, raised, [(p, n+p) for p in range(n)])
                np.testing.assert_allclose(plus @ u, 0, atol=2e-15)
                blocks = operators.toarray().reshape(n*n, ncsf, ncsf)
                for q in range(n):
                    for p in range(n):
                        epq = one_body(det, det, [(p, q), (n+p, n+q)])
                        np.testing.assert_allclose(epq @ u, u @ blocks[p+n*q], rtol=0, atol=2e-15)

    def test_three_electron_phases(self):
        # Alpha strings (01, 02, 12), beta strings (0, 1, 2), beta varying fastest.
        expected = np.zeros((8, 9))
        expected[range(6), [1, 5, 0, 8, 3, 7]] = [1, 1, -1, 1, -1, -1]
        # Three singly occupied orbitals, first pair coupled to S_01=0 then 1.
        expected[6, [4, 6]] = -1 / np.sqrt(2)
        expected[7, [2, 4, 6]] = np.array([2, 1, -1]) / np.sqrt(6)
        np.testing.assert_allclose(build_operators(3, 2, 1)[0].toarray(), expected, rtol=0, atol=2e-15)

    def test_cli(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "table.bgcsf"
            args = ["--norb", "3", "--out", str(path)]
            main(args + ["--nelec", "3", "--nspin", "1"])
            data = path.read_bytes()
            self.assertEqual(struct.unpack_from("<8s6Q", data), (b"BGCSF01\n", 3, 2, 1, 9, 8, 50))
            main(args + ["--nalpha", "2", "--nbeta", "1"])
            self.assertEqual(path.read_bytes(), data)
            main(args + ["--nelec", "2"])
            self.assertEqual(struct.unpack_from("<8s5Q", path.read_bytes()), (b"BGCSF01\n", 3, 1, 1, 9, 6))
            for invalid in ["--nelec 3", "--nelec 2 --nspin 1", "--nalpha 1 --nbeta 2",
                            "--nelec 9 --nspin 1", "--nalpha 2 --nbeta 1 --nspin 0",
                            "--nelec 2 --nbeta 1", "--nalpha 2 --nbeta 0"]:
                with self.subTest(invalid=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    main(args + invalid.split())


if __name__ == "__main__":
    unittest.main()
