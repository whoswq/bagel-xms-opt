"""Numerical consistency diagnostics, independent of solver termination."""
from decimal import Decimal
from itertools import combinations
from math import fsum, hypot, isfinite, sqrt

ENERGY = 1.e-9
VECTOR = 1.e-8
OPERATOR = 1.e-11
LEVELS = ('within_target', 'over_target', 'investigate')


def measure(error, target):
    if not (isfinite(target) and target > 0 and isfinite(error) and error >= 0):
        raise ValueError('Invalid norm or tolerance')
    # The decimal boundary 1e-6 / 1e-9 rounds just below 1000 in binary64.
    boundary = float(Decimal(str(target)) * 1000)
    ratio = 1000.0 if error == boundary else error / target
    if not isfinite(ratio):
        raise ValueError('Overflow in normalized deviation')
    level = 0 if ratio <= 1 else 1 if ratio < 1000 else 2
    return dict(error=error, target=target, ratio=ratio, accuracy=LEVELS[level])


def energy(a, b):
    return measure(abs(a-b), ENERGY)


def states(left, right):
    if not left or len(left) != len(right):
        raise ValueError('Inconsistent number of states')
    for i, (a, b) in enumerate(zip(left, right)):
        yield f'E{i}', energy(a, b)
    for i, j in combinations(range(len(left)), 2):
        yield f'E{j}-E{i}', energy(left[j]-left[i], right[j]-right[i])


def vectors(left, right, coupling=False):
    """All atoms and both directions of a NAC pair share one global phase."""
    if not left or len(left) != len(right) or len(left) % 3:
        raise ValueError('Expected matching Cartesian vectors')
    phase = -1 if coupling and fsum(a*b for a, b in zip(left, right)) < 0 else 1
    for i in range(0, len(left), 3):
        a, b = left[i:i+3], right[i:i+3]
        target = VECTOR * max(1., hypot(*a), hypot(*b))
        error = hypot(*(x-phase*y for x, y in zip(a, b)))
        yield dict(measure(error, target), phase=phase)


def operator(blocks):
    """Stream (left, right, multiplicities) for all unique entries of one object.

    Use 1 for dense entries, 2 for symmetric off-diagonals, etc. A block
    is never accepted independently of the norm of the entire tensor.
    """
    n = 0
    a = b = diff = 0.
    for left, right, weights in blocks:
        for x, y, w in zip(left, right, weights, strict=True):
            if not isinstance(w, int) or w < 1:
                raise ValueError('Expected positive integer multiplicity')
            scale = sqrt(w)
            a, b = hypot(a, x*scale), hypot(b, y*scale)
            diff = hypot(diff, (x-y)*scale)
            n += w
    if not n:
        raise ValueError('Empty tensor')
    return dict(measure(diff, OPERATOR * max(1., a, b)), count=n)


def compare(a, b):
    if a['energies'].keys() != b['energies'].keys() or a['vectors'].keys() != b['vectors'].keys():
        raise ValueError('Different observables')
    for stage, left in a['energies'].items():
        right = b['energies'][stage]
        for item, delta in states(left, right):
            yield dict(stage=stage, item=item, **delta)
        if stage == 'casscf':
            yield dict(stage=stage, item='average', **energy(fsum(left)/len(left), fsum(right)/len(right)))
    for stage, left in a['vectors'].items():
        for i, delta in enumerate(vectors(left, b['vectors'][stage], stage == 'nac')):
            yield dict(stage=stage, item=f'atom_{i+1}', **delta)
