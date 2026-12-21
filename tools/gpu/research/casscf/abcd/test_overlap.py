"""Small independent checks of the TPE orbital and state diagnostics."""
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from overlap import Snapshot, angle, compare, inner, occupations
from rhf_orbitals import canonical, inputs


class TestOrbitals(unittest.TestCase):
    def test_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/'rhf'
            inputs(root)
            ref = json.loads((HERE.parent/'diagnostic_inputs.json').read_text())['ta']['input'][:2]
            ref[0].pop('gpu')
            for mode in ('cpu-fp64', 'cpu-high', 'gpu-fp64', 'gpu-high'):
                mol, hf = json.loads((root/(mode+'.json')).read_text())['bagel']
                gpu = mol.pop('gpu', None)
                self.assertEqual(hf.pop('compensated_df', False), mode == 'cpu-high')
                self.assertEqual([mol, hf], ref)
                self.assertEqual(gpu is not None, mode.startswith('gpu'))
                if gpu:
                    self.assertFalse(gpu['reference_metric'])
                    self.assertEqual(gpu['ozaki2'], mode == 'gpu-high')
                    self.assertEqual(gpu['metric_inverse'], 'spectral' if gpu['ozaki2'] else 'fp64')

    def test_recover_archived_permutation(self):
        mo = np.arange(36., dtype='<f8').reshape(6, 6)
        cas = dict(nclosed=2, nact=2, active=[2, 5])
        packed = mo[:, [0, 2, 1, 4, 3, 5]].tobytes(order='F')
        self.assertEqual(canonical(packed, cas), mo.tobytes(order='F'))
        for active in ([2, 2], [3, 2], [1, 7]):
            with self.assertRaises(ValueError):
                canonical(packed, dict(cas, active=active))

    def test_rotation_and_small_angle(self):
        m = np.eye(5)[:, :3]
        n = m[:, [1, 2, 0]].copy()
        n[:, 0] *= -1.
        self.assertLess(angle(m, n), 1.e-14)
        n[4, 2] = 2.e-10
        self.assertAlmostEqual(angle(m, n), 2.e-10, delta=1.e-14)

    def test_occupation_order(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'occupation'
            f.write_text('6 3 5')
            np.testing.assert_array_equal(occupations(f, 3), [[1, 2], [0, 1], [0, 2]])
            for bad in ['3 5', '1 3 5', '1 2 2', '1 2 8']:
                f.write_text(bad)
                with self.assertRaises(ValueError):
                    occupations(f, 3)


class TestStates(unittest.TestCase):
    def test_explicit_determinants(self):
        rng = np.random.default_rng(21)
        closed = 2
        strings = np.asarray(list(itertools.combinations(range(3), 2)))
        x = Snapshot(np.eye(6)[:, :5], rng.normal(size=(2, 3, 3)), (strings, strings[::-1]))
        y = Snapshot(np.zeros_like(x.mo), rng.normal(size=(2, 3, 3)), (strings[::-1], strings))
        # Include distinct alpha and beta orderings, and a closed direction
        # that leaves the closed space entirely in the second geometry.
        for y.mo in (np.linalg.qr(rng.normal(size=x.mo.shape))[0], x.mo[:, [0, 2, 1, 4, 3]]):
            cross = x.mo.T @ y.mo
            exact = np.zeros((2, 2))
            def orbitals(block, row):
                return np.r_[np.arange(closed), block[row] + closed]
            for i, j, a, b in itertools.product(range(3), repeat=4):
                indices = [(orbitals(u, k), orbitals(v, l)) for u, v, k, l in
                           zip(x.strings, y.strings, (i, j), (a, b))]
                factor = np.prod([np.linalg.det(cross[np.ix_(r, c)]) for r, c in indices])
                exact += np.outer(x.ci[:, i, j], y.ci[:, a, b])*factor
            np.testing.assert_allclose(inner(x, y, closed), exact, rtol=1.e-12, atol=1.e-13)

    def test_state_sign_and_exchange(self):
        ci = np.zeros((2, 2, 2))
        ci[0, 0, 0] = ci[1, 1, 1] = 1.
        strings = (np.array([[0], [1]]),)*2
        x = Snapshot(np.eye(3), ci, strings).normalized(1)
        y = Snapshot(np.eye(3), -ci[::-1], strings).normalized(1)
        result = compare(x, y, 1)
        self.assertTrue(result['swap_preferred'])
        np.testing.assert_allclose(result['abs_overlap'], [[0., 1.], [1., 0.]])
        with self.assertRaises(ValueError):
            Snapshot(np.eye(3), np.zeros_like(ci), strings).normalized(1)


if __name__ == '__main__':
    unittest.main()
