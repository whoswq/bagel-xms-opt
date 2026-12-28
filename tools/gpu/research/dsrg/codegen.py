# SPDX-License-Identifier: GPL-3.0-or-later
"""Compile the spin sums in P (H1 + R1) Q T1st P, before Hermitization.

A key lists excitation lines in (hole, particle) order. A double is the
vacuum-normal product E_ai,bj, with one spin variable per line. Cores
are full, virtuals empty. All remaining operators act on active CSFs.
Run this module to emit the actual einsum program as readable text.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import product
from typing import NamedTuple


class Term(NamedTuple):
    left: str
    right: str
    equation: str
    coefficient: float


def sector(key):
    return f"{key.count('c')}h{key.count('v')}p"


def _ops(key, start, dagger):
    # (orbital id, creation). The two ends of a line share id // 2.
    up = list(range(start + (0 if dagger else 1), start + len(key), 2))
    return [(p, True) for p in up] + [(p ^ 1, False) for p in reversed(up)]


def _expand(types, ops, spin, index, sign):
    # Extract a closed-shell contraction, then normal order the active
    # string by the canonical anticommutation relations.
    for i, (p, create) in enumerate(ops):
        if types[p] != "u":
            if create != (types[p] == "c"):
                return
            for j in range(i + 1, len(ops)):
                q, other = ops[j]
                if types[p] == types[q] and create != other:
                    yield from _pair(types, ops, spin, index, sign, i, j)
            return
    for i in range(len(ops) - 1):
        if not ops[i][1] and ops[i+1][1]:
            yield from _pair(types, ops, spin, index, sign, i, i+1)
            flip = ops[:i] + [ops[i+1], ops[i]] + ops[i+2:]
            yield from _expand(types, flip, spin, index, -sign)
            return
    top = [p for p, create in ops if create]
    bottom = [p for p, create in reversed(ops) if not create]
    assert len(top) == len(bottom) == len({spin[p//2] for p in top})
    # Closed spin loops sum to two. Reunite free spin lines in E order.
    weight = sign * 2 ** (len(set(spin)) - len(top))
    out = ""
    for p in top:
        j = next(j for j, q in enumerate(bottom) if spin[p//2] == spin[q//2])
        weight *= (-1) ** j
        out += index[p] + index[bottom.pop(j)]
    yield "".join(index), out, weight


def _pair(types, ops, spin, index, sign, i, j):
    p, q = ops[i][0], ops[j][0]
    new = [spin[p//2] if s == spin[q//2] else s for s in spin]
    labels = index.copy()
    labels[q] = labels[p]
    yield from _expand(types, ops[:i]+ops[i+1:j]+ops[j+1:], new, labels,
                       sign * (-1) ** (j-i-1))


def _weight(key):
    # The factor 1/2 in T2 is cancelled for distinct exchanged blocks.
    return 0.5 if key[:2] == key[2:] else 1.0


@lru_cache(None)
def program():
    keys = ["cu", "cv", "uv"]
    for i, a, j, b in product("cu", "uv", "cu", "uv"):
        if i+a <= j+b and i+a+j+b != "uuuu":
            keys.append(i+a+j+b)
    blocks = defaultdict(list)
    for left, right in product(keys, repeat=2):
        if sector(left) != sector(right):
            continue
        n = len(left)
        ops = _ops(left, 0, True) + _ops(right, n, False)
        labels = list("abcdefgh"[:len(ops)])
        spins = list(range(len(ops)//2))
        for indices, out, w in _expand(left+right, ops, spins, labels, 1):
            assert len(out) <= 6
            eq = f"{indices[:n]},{indices[n:]}->{out}"
            blocks[sector(left)].append(Term(left, right, eq, w*_weight(left)*_weight(right)))
    return {key: tuple(blocks[key]) for key in sorted(blocks)}


@lru_cache(None)
def transpose_program(terms, left):
    """Transpose each bilinear Wick contraction with either operand fixed.

    In the transposed program the first input is indexed by active rank
    and the last key identifies the excitation block to accumulate.
    """
    result = []
    for l, r, eq, scale in terms:
        inputs, out = eq.split("->")
        x, y = inputs.split(",")
        if not left:
            x, y, l, r = y, x, r, l
        result.append((len(out)//2, r, l, out+","+y+"->"+x, scale))
    return tuple(result)


@lru_cache(None)
def transpose_groups(terms, left):
    """Group every contribution to the same adjoint tensor."""
    groups = defaultdict(list)
    for term in transpose_program(terms, left):
        groups[term[2]].append(term)
    return tuple((key, tuple(rows)) for key, rows in groups.items())


def transpose_cuda(name, rows):
    """Emit one small-sector kernel. All summed indices are active.

    Thread coordinates follow the output key. A transposed Wick equation
    can rename these free indices, so map them by position for each row.
    """
    key = rows[0][2]
    ranks = sorted({row[0] for row in rows})
    sources = sorted({row[1] for row in rows})
    args = [f"const double *w{r}" for r in ranks]+[f"const double *x{k}" for k in sources]
    code = [f'extern "C" __global__ void {name}(int count, int nc, int nu, int nv,',
            ", ".join(args)+", double *dest) {",
            "int tid = blockIdx.x * blockDim.x + threadIdx.x;",
            "if (tid >= count) return;",
            "int rem = tid; double sum = 0.;"]
    for i in reversed(range(len(key))):
        code.append(f"int q{i} = rem % n{key[i]}; rem /= n{key[i]};")
    width = 0
    for rank, source, _, eq, factor in rows:
        inputs, output = eq.split("->")
        w, x = inputs.split(",")
        contracted = [t for t in w if t in x]
        width = max(width, len(contracted))
        symbols = {s: f"q{i}" for i, s in enumerate(output)}
        for s in contracted:
            assert source[x.index(s)] == "u"
            symbols[s] = s
            code.append(f"for(int {s}=0; {s}<nu; ++{s})")

        def index(subscripts, spaces):
            value = "0"
            for s, space in zip(subscripts, spaces):
                value = f"({value}*n{space}+{symbols[s]})"
            return value

        iw, ix = index(w, "u"*len(w)), index(x, source)
        code.append(f"sum += {factor} * w{rank}[{iw}] * x{source}[{ix}];")
    code.append("dest[tid] = sum; }")
    return "\n".join(code), ranks, sources, width


def lower_three():
    """Single contractions for the active normal-ordered two-body projection.

    Slot i supplies the creation and j the annihilation. Crossed spin lines
    reconnect the two spectator endpoints and contribute -1/2 for a singlet.
    """
    for i, j in product(range(3), repeat=2):
        p, q = "ace", list("bdf")
        pair = p[i] + q[j]
        q[j] = q[i]
        rest = "".join(p[k]+q[k] for k in range(3) if k != i)
        yield pair, rest, (1.0 if i == j else -0.5)


@lru_cache(None)
def gemm_plan(eq):
    """Lower a binary Wick term to a matrix product and a permutation."""
    inputs, out = eq.split("->")
    left, right = inputs.split(",")
    shared = [s for s in left if s in right]
    free = "".join(s for s in left+right if s not in shared)
    if (set(out) != set(free) or len(free) != len(out) or
            len(set(left)) != len(left) or len(set(right)) != len(right)):
        raise ValueError(f"unexpected contraction {eq}")
    axes = tuple(tuple(x.index(s) for s in shared) for x in (left, right))
    return axes, tuple(free.index(s) for s in out)


@lru_cache(None)
def fold_plan():
    # A single permuted sum K of W3 feeds both K . Gamma2 and gamma . K.
    return tuple((tuple("abcdef".index(i) for i in pair+rest), scale)
                 for pair, rest, scale in lower_three())


if __name__ == "__main__":
    for name, terms in program().items():
        for left, right, eq, coef in terms:
            print(f"{name} W{len(eq.split('>')[1])//2} += {coef:+g} einsum('{eq}', M.{left}, T.{right})")
    for pair, rest, coef in lower_three():
        print(f"NO2B {coef:+g} W3.abcdef (gamma.{pair} dGNO2.{rest} + Gamma2.{rest} dgamma.{pair})")
