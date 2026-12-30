"""Verify the small-system spin oracle against a determinant Hamiltonian."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None
else:
    from tools.gpu.bench import check_adc


def determinant_problem(eps, b, o):
    """Independent MP expansion using exact one-body excitation operators.

    On an off-diagonal pair of singles the second-order SS contribution
    averages the two energy denominators for each intermediate triple.
    The first-order SD coupling is retained explicitly, so no doubles
    enter that SS sum. Subtract the second-order ground-state shift.
    """
    n = len(eps)
    occ = tuple(range(2*o))
    det = [d for d in combinations(range(2*n), 2*o) if sum(x % 2 for x in d) == o]
    order = np.array([len(set(d) - set(occ)) for d in det])
    zero = np.array([sum(eps[x//2] for x in d) for d in det])
    e = np.zeros((n, n, len(det), len(det)))
    for col, d in enumerate(det):
        for q in d:
            for p in range(q % 2, 2*n, 2):
                replaced = list(d)
                replaced[replaced.index(q)] = p
                if len(set(replaced)) == len(d):
                    sign = (-1)**(d.index(q) + sorted(replaced).index(p))
                    e[p//2, q//2, det.index(tuple(sorted(replaced))), col] += sign
    eri = np.einsum('pqk,rsk->pqrs', b, b)
    # The one-body counterterm keeps the given diagonal Fock operator fixed.
    h = -2*np.einsum('pqii->pq', eri[:, :, :o, :o]) + np.einsum('piiq->pq', eri[:, :o, :o, :])
    h -= 0.5*np.einsum('prrq->pq', eri)
    fluct = np.einsum('pq,pqij->ij', h, e)
    fluct += 0.5*np.einsum('pqrs,pqik,rskj->ij', eri, e, e, optimize=True)
    two = order == 2
    corr = np.sum(fluct[0, two]**2 / (zero[0] - zero[two]))
    singles = e[o:, :o, :, 0].transpose(1, 0, 2).reshape(-1, len(det)) / np.sqrt(2)
    es = (singles**2) @ zero
    ss = np.diag(es - zero[0]) + singles @ fluct @ singles.T
    ss -= np.eye(len(es)) * (fluct[0, 0] + corr)
    triples = order == 3
    w = singles @ fluct[:, triples]
    term = (w / (es[:, None] - zero[triples])) @ w.T
    ss += 0.5*(term + term.T)
    ds = fluct[two] @ singles.T
    return corr, ss, ds, zero[two] - zero[0]


@unittest.skipUnless(np is not None, 'NumPy and SciPy required for spin ADC check')
class SpinADC(unittest.TestCase):
    def test_dump_and_log(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            dump, log = Path(root)/'dump.bin', Path(root)/'run.log'
            np.array([-0.5, 0.25, 0., 0., 0., 0.], dtype='<f8').tofile(dump)
            log.write_text('ADC_DIM o=1 v=1 q=1\nADC_ROOT root=1 omega=0.75 singles=1\n'
                           'ADC_RESULT converged=1 nroots=1 correlation=0\n')
            self.assertEqual(check_adc.main([str(dump), '--log', str(log)]), 0)
            self.assertEqual(check_adc.main([str(dump), '--o', '1', '--v', '1', '--q', '1', '--nroots', '1']), 0)
            with self.assertRaises(SystemExit):
                check_adc.main([str(dump), '--log', str(log), '--v', '2'])

    def test_exact_model(self):
        o = 2
        eps = np.array([-1.1, -0.8, 0.2, 0.7, 1.3])
        b = np.random.default_rng(506).normal(scale=0.08, size=(5, 5, 7))
        b += b.swapaxes(0, 1)
        corr, ss, ds, dd = determinant_problem(eps, b, o)
        ref, m = check_adc.matrix(eps, b, o)
        n = len(ss)
        self.assertAlmostEqual(ref, corr, places=13)
        np.testing.assert_allclose(m[:n, :n].toarray(), ss, atol=1e-13, rtol=0)
        # Determinant signs and the ordering of the doubles may differ.
        # Compare the coupling Gram matrix within each energy subspace.
        got_d = m.diagonal()[n:]
        got_b = m[n:, :n].toarray()
        np.testing.assert_allclose(np.sort(got_d), np.sort(dd), atol=1e-13, rtol=0)
        for energy in np.unique(dd):
            x = ds[np.isclose(dd, energy)]
            y = got_b[np.isclose(got_d, energy)]
            np.testing.assert_allclose(x.T @ x, y.T @ y, atol=1e-13, rtol=0)
        direct = np.block([[ss, ds.T], [ds, np.diag(dd)]])
        w, z = np.linalg.eigh(direct)
        _, roots, weights, _ = check_adc.solve(eps, b, o, 3)
        np.testing.assert_allclose(roots, w[:3], atol=1e-12, rtol=0)
        np.testing.assert_allclose(weights, (z[:n, :3]**2).sum(axis=0), atol=1e-12, rtol=0)

    def test_log_comparison_and_limits(self):
        log = ('ADC_ROOT root=1 omega=0.3 singles=0.95\n'
               'ADC_RESULT converged=1 nroots=1 correlation=-0.05\n')
        with redirect_stdout(StringIO()):
            self.assertTrue(check_adc.compare(log, -0.05, np.array([0.3]), np.array([0.95])))
            self.assertFalse(check_adc.compare(log, -0.06, np.array([0.3]), np.array([0.95])))
            self.assertFalse(check_adc.compare(log, -0.05, np.array([0.3]), np.array([0.9])))
        check_adc.dimensions(4, 53, 139)
        with self.assertRaises(ValueError):
            check_adc.dimensions(50, 100, 300)


if __name__ == '__main__':
    unittest.main()
