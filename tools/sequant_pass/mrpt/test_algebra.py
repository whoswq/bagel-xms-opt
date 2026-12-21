"""Exact small Fock-space tests, independent of the SMITH and FCI equations."""
from itertools import product
from random import Random
import unittest

if __package__:
    from .algebra import Tensor, Term, collapse, normal_order
else:
    from algebra import Tensor, Term, collapse, normal_order


def matrix_elements(operators, orbitals, spins, bra, ket):
    """Apply the original string right to left to occupation-number states."""
    total = 0
    lines = sorted({s for _, _, s in operators})
    for values in product(range(spins), repeat=len(lines)):
        assignment = dict(zip(lines, values))
        for determinant, coefficient in enumerate(ket):
            for create, orbital, spin in reversed(operators):
                bit = 1 << (spins * orbitals[orbital] + assignment[spin])
                if bool(determinant & bit) == create:
                    break
                if bin(determinant & (bit - 1)).count('1') % 2:
                    coefficient *= -1
                determinant ^= bit
            else:
                total += coefficient * bra[determinant]
    return total


def normal_string(axes):
    k = len(axes) // 2
    return ([(True, axes[i], i) for i in range(k)] +
            [(False, axes[i+k], i) for i in reversed(range(k))])


class Wick(unittest.TestCase):
    def test_occupation_basis(self):
        # Include the double-excitation product used for the projected 4-RDM.
        cases = [
            [(False, 'r', 0), (False, 's', 1), (True, 'q', 1), (True, 'p', 0)],
            [(True, 'p', 0), (True, 'r', 1), (False, 's', 1), (False, 'q', 0),
             (True, 't', 2), (True, 'v', 3), (False, 'w', 3), (False, 'u', 2)],
            [(True, 'p', 0), (False, 'q', 0), (True, 'r', 1), (False, 's', 1),
             (True, 't', 2), (False, 'u', 2)],
        ]
        rng = Random(3)
        for spins, norb in ((1, 4), (2, 3)):
            bra, ket = ([rng.randrange(-4, 5) for _ in range(1 << (spins * norb))]
                        for _ in range(2))
            for operators in cases:
                terms = normal_order(operators, spins)
                for trial in range(30):
                    orbitals = {x: (rng.randrange(norb) if trial else 0) for _, x, _ in operators}
                    def element(ops):
                        return matrix_elements(ops, orbitals, spins, bra, ket)
                    value = sum(t.scale * element(normal_string(t.factors[0].axes))
                                for t in terms
                                if all(orbitals[x] == orbitals[y] for x, y in t.deltas))
                    self.assertEqual(value, element(operators))

    def test_closed_delta_loop(self):
        dest, term, axes = collapse(Tensor('out', ('x', 'y')),
                                    Term(1, (), (('x', 'y'), ('p', 'q'))))
        self.assertEqual(dest.axes, ('x', 'x'))
        self.assertEqual(axes, ('x', 'p'))
        self.assertFalse(term.deltas)

    def test_unpaired(self):
        with self.assertRaises(ValueError):
            normal_order([(True, 'p', 0), (False, 'q', 1)])


if __name__ == '__main__':
    unittest.main()
