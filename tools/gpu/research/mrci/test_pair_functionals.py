# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent checks of the state-specific MR-ACPF and MR-AQCC functionals."""

import os
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.linalg import eigh

from . import aqcc_equations
from .aqcc import davidson, solve
from .test_csf import full_graph, random_problem


def _dense_root(h, cas, e, ref, g):
    """Full generalized spectrum for one fixed reference energy, with root following."""
    weight = np.full(len(h), g)
    weight[cas] = 1.
    delta, u = eigh(h - e*np.eye(len(h)), np.diag(weight))
    u /= np.linalg.norm(u, axis=0)
    target = np.argmax(np.abs(ref @ u[cas]))
    return e + delta[target], u[:, target]


def _matrix_run(h, ci, method):
    k = len(ci)
    op = SimpleNamespace(cas=k, dim=len(h), xp=np, diag=h.diagonal(), apply=lambda x: h @ x)
    return davidson(op, h.diagonal()[:ci.shape[1]], ci, 4, method=method,
                    tol=1.e-11, verbose=False, return_vectors=True)


class TestPairFunctionals(unittest.TestCase):
    def test_generated_gradient(self):
        # The step probes the literal quotient in Eq. 10 of doi:10.1021/acs.jpca.5c02047.
        # Use an unnormalized, nonstationary vector so every term contributes.
        rng = np.random.default_rng(214)
        h = rng.normal(size=(7, 7))
        h += h.T
        x = rng.normal(size=7)
        ref = -2.51
        p, q = x[:3] @ x[:3], x[3:] @ x[3:]
        for method, g in (("acpf", 1./3.), ("aqcc", 3./5.)):
            with self.subTest(method=method):
                def functional(y):
                    return (y @ h @ y - ref*(y @ y))/(y[:3] @ y[:3] + g*(y[3:] @ y[3:]))

                factor = aqcc_equations.weight(6, method)
                delta = aqcc_equations.correlation(x @ h @ x, p, q, ref, factor)
                self.assertAlmostEqual(delta, functional(x), 13)
                shift = np.repeat(aqcc_equations.offsets(ref, delta, factor), [3, 4])
                gradient = 2*(h @ x - shift*x)/(p + g*q)
                step = 1.e-5
                numerical = [(functional(x+d)-functional(x-d))/(2*step)
                             for d in step*np.eye(len(h))]
                np.testing.assert_allclose(gradient, numerical, rtol=0., atol=5.e-10)

    def test_full_singlet_graph(self):
        self._check_graph("cpu")

    @unittest.skipUnless(os.environ.get("BAGEL_TEST_CUDA") == "1", "requires a CUDA device")
    def test_full_singlet_graph_cuda(self):
        self._check_graph("cuda")

    def _check_graph(self, backend):
        # One frozen pair, one correlated inactive pair, CAS(2,2), two virtuals.
        # The independent unrestricted GUGA graph is projected after applying H.
        args = random_problem(1)
        args[0][np.diag_indices(6)] += [-6., -5., -.5, .5, 5., 6.]
        h, cas = full_graph(*args)
        e, ci = np.linalg.eigh(h[np.ix_(cas, cas)])
        keys = ("h1", "df", "enuc", "nclosed", "nfrozen", "nact", "nelec_active")
        data = dict(zip(keys, args), e_cas=e[:2], ci=ci[:, :2])
        # P includes the third (untargeted) CAS eigenvector too. Only four
        # electrons enter the factor, even though the CSF graph has six.
        for method, g in (("acpf", .5), ("aqcc", 5./6.)):
            exact = [_dense_root(h, cas, en, v, g) for en, v in zip(e[:2], ci[:, :2].T)]
            for mixed in (False, True):
                with self.subTest(method=method, mixed=mixed):
                    result = solve(data, method=method, backend=backend, mixed=mixed, verbose=False)
                    self.assertEqual(result["backend"], backend)
                    self.assertEqual(result["csfs"], 43)
                    self.assertIsNone(result["precision_fallback"])
                    self.assertEqual(result["precision"], "mixed" if mixed else "fp64")
                    if mixed:
                        self.assertGreater(result["approximate_vectors"], 0)
                        self.assertGreater(result["refreshes"], 0)
                    self.assertLessEqual(max(result["residual"]), 1.e-9)
                    np.testing.assert_allclose(result["energy_Eh"], [en for en, _ in exact],
                                               atol=2.e-11, rtol=0.)
                    np.testing.assert_allclose(result["cas_weight"],
                                               [x[cas] @ x[cas] for _, x in exact],
                                               atol=1.e-9, rtol=0.)

    def test_reordered_nonorthogonal_roots(self):
        # The second CAS reference becomes lower in energy. A common shift or
        # enforcing orthogonality between the two roots would change both answers.
        h = np.array([[0., 0., 0., .03, .02], [0., .06, 0., .08, .45],
                      [0., 0., .3, .05, .1], [.03, .08, .05, .73, .08],
                      [.02, .45, .1, .08, 1.32]])
        ci = np.eye(3, 2)
        for method, g in (("acpf", .5), ("aqcc", 5./6.)):
            with self.subTest(method=method):
                result = _matrix_run(h, ci, method)
                energies = result["energy_Eh"]
                x = np.asarray(result["vectors"])
                self.assertGreater(energies[0], energies[1])
                self.assertGreater(abs(x[0] @ x[1]), 1.e-4)
                for i, v in enumerate(x):
                    e0 = h[i, i]
                    en, u = _dense_root(h, np.arange(3), e0, ci[:, i], g)
                    self.assertAlmostEqual(energies[i], en, 11)
                    np.testing.assert_allclose(v*np.sign(v @ u), u, atol=1.e-9, rtol=0.)
                    residual = h @ v - energies[i]*v
                    residual[3:] += (1.-g)*(energies[i]-e0)*v[3:]
                    self.assertLessEqual(np.linalg.norm(residual), 1.e-11)

    def test_degenerate_reference_rotation(self):
        h = np.array([[0., 0., .1, 0.], [0., 0., 0., .2],
                      [.1, 0., .7, 0.], [0., .2, 0., .8]])
        for method in ("acpf", "aqcc"):
            with self.subTest(method=method):
                baseline = _matrix_run(h, np.eye(2), method)
                rotated = _matrix_run(h, np.array([[1., -1.], [1., 1.]])/np.sqrt(2.), method)
                np.testing.assert_allclose(sorted(rotated["energy_Eh"]), sorted(baseline["energy_Eh"]),
                                           atol=2.e-12, rtol=0.)

    def test_separated_pairs(self):
        # Each isolated two-electron fragment has one filled active orbital
        # and one virtual. Only the pair excitation couples to the reference.
        # The m-copy SD space omits simultaneous pair excitations. The
        # symmetric channel obeys g*delta^2 - gap*delta - m*v^2 = 0.
        v, gap = .55**2, 1.8
        defects = {}
        for m in (1, 2):
            df = np.zeros((m, 2*m, 2*m))
            for i in range(m):
                df[i, i, m+i] = df[i, m+i, i] = .55
            e0 = -1.27*m
            data = dict(h1=np.diag(np.repeat([-.7, .2], m)), df=df, enuc=.13*m,
                        nclosed=0, nfrozen=0, nact=m, nelec_active=2*m,
                        e_cas=np.array([e0]), ci=np.ones((1, 1)))
            for method, g in (("acpf", 1./m), ("aqcc", 1. if m == 1 else 5./6.)):
                with self.subTest(copies=m, method=method):
                    result = solve(data, method=method, backend="cpu", verbose=False)
                    corr = result["energy_Eh"][0] - e0
                    self.assertAlmostEqual(corr, (gap-np.sqrt(gap**2+4*g*m*v**2))/(2*g), 12)
                    if m == 1:
                        defects[method] = -2*corr
                    else:
                        defects[method] += corr
        self.assertAlmostEqual(defects["acpf"], 0., 12)
        self.assertGreater(defects["aqcc"], 1.e-4)


if __name__ == "__main__":
    unittest.main()
