"""Verify the compressed CSF wavefunction against explicit ordered columns."""
import unittest
import numpy as np

from .solver import solve, Problem
from .sigma import Hamiltonian
from .test_solver import fixture
from .wave import lift


class WaveTests(unittest.TestCase):
    def test_lift(self):
        args = fixture()
        pr = Problem(*args, 2, np, 128)
        rng = np.random.default_rng(41)
        for particles in (1, 2):
            if particles == 1:
                dst, x = pr._single(False, True)
            else:
                dst, x = pr._double(0, 2)
            op = Hamiltonian(dst, np, 2**24).bind(pr.ha, pr.ga)
            b, action = (x, op) if particles == 1 else pr._explicit(0, 2, x, op, 3)
            e = np.tile(pr.e, len(pr.vir))
            weight = rng.normal(size=(3 * len(e), len(e)))
            powers = [x]
            full = [b]
            for _ in range(2):
                powers.append(op(powers[-1], pr.origin))
                full.append(action(full[-1]) - e * full[-1])
            value = lift(pr, dst, powers, weight, particles)
            np.testing.assert_allclose(value, np.column_stack(full) @ weight, rtol=1.0e-12, atol=1.0e-13)

    def test_normalized(self):
        args = fixture()
        wave = {}
        z = solve(*args, frozen=2, wave=wave)
        ref = solve(*args, frozen=2)
        np.testing.assert_allclose(z["energies"], ref["energies"], atol=1.0e-12, rtol=0.0)
        x = np.vstack([wave[k].reshape(-1, 2) for k in ("zero", "one", "two")])
        np.testing.assert_allclose(x.T @ x, np.eye(2), atol=1.0e-12, rtol=0.0)
        with self.assertRaises(ValueError):
            solve(*args, frozen=1, wave={})
