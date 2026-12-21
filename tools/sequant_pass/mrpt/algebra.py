"""Spin-free Wick expansion and a small real tensor-product IR.

The natural RDM axes are grouped creation and annihilation indices.  Paired
spins are summed, with annihilators in reverse order in the operator string.
No bra/ket or spatial orbital symmetry is assumed.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Tensor:
    name: str
    axes: tuple

    def map(self, labels):
        return Tensor(self.name, tuple(labels[i] for i in self.axes))


@dataclass(frozen=True)
class Term:
    scale: Fraction
    factors: tuple
    deltas: tuple = ()
    e0_power: int = 0


def parity(seq):
    return (-1)**sum(a > b for i, a in enumerate(seq) for b in seq[i+1:])


def normal_order(operators, spins=2):
    """Expand a product of (creation?, orbital, spin line) triples.

    Every spin line initially connects exactly one creator and annihilator.
    A contraction joins two lines or closes a spin loop.  The latter alone
    gives the spin multiplicity.  Work with distinct symbolic orbitals before
    identifying coincident slots in the lowered expression.
    """
    operators = tuple(operators)
    lines = [s for create, x, s in operators if create]
    if len(set(lines)) != len(lines) or Counter(lines) != Counter(
            s for create, x, s in operators if not create):
        raise ValueError("unpaired spin lines")
    terms = Counter()

    def visit(ops, weight, deltas):
        for i, (left, right) in enumerate(zip(ops, ops[1:])):
            if left[0] or not right[0]:
                continue
            _, x, s = left
            _, y, t = right
            pre, post = ops[:i], ops[i+2:]
            visit(pre + (right, left) + post, -weight, deltas)
            rest = tuple((c, a, s if u == t else u) for c, a, u in pre + post)
            visit(rest, weight * (spins if s == t else 1), deltas + ((y, x),))
            return
        k = len(ops) // 2
        # The same pair permutation acts on both halves of a normal RDM.
        # Match each creation axis to its annihilation axis.  Reversing the
        # annihilator list accounts for the conventional RDM ordering.
        creates = ops[:k]
        destroys = ops[k:][::-1]
        order = sorted(range(k), key=lambda i: creates[i][1])
        match = {u: j for j, (_, _, u) in enumerate(destroys)}
        paired = [match[creates[i][2]] for i in order]
        axes = tuple(creates[i][1] for i in order) + tuple(destroys[j][1] for j in paired)
        terms[Tensor("rdm%d" % k, axes), tuple(sorted(deltas))] += (
            weight * parity(order) * parity(paired))

    visit(operators, 1, ())
    return tuple(Term(Fraction(c), (tensor,), ds)
                 for (tensor, ds), c in terms.items() if c)


def hole2():
    return normal_order([(False, 'r', 0), (False, 's', 1),
                         (True, 'q', 1), (True, 'p', 0)])


def collapse(output, term):
    """Substitute Kronecker deltas in both reads and writes (diagonal scatter).

    Preserve even an index that occurs only in a delta as a loop dimension.
    """
    indices = list(output.axes)
    for factor in term.factors:
        indices.extend(factor.axes)
    for x, y in term.deltas:
        indices.extend([x, y])
    labels = {i: i for i in indices}
    for x, y in term.deltas:
        a, b = labels[x], labels[y]
        labels = {i: a if j == b else j for i, j in labels.items()}
    return (output.map(labels),
            Term(term.scale, tuple(f.map(labels) for f in term.factors), (), term.e0_power),
            tuple(dict.fromkeys(labels.values())))
