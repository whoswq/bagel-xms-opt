#!/usr/bin/env python3
"""Generate the real, diagonal-state SC-NEVPT2 A3/A3t two-electron diagrams.

All RDM labels here are interleaved (creation, annihilation) pairs, as in
FCI::rdm34.  The emitter converts normal RDMs to NEVPT2's grouped layout.
The integral V[de,fa] is in physicists' order.  The external indices are
(p,q,r,s,a,c) = (c',a',b',b,a,c) and d,e,f are summed.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrpt.algebra import normal_order

OUTPUT = Path(__file__).resolve().parents[3] / 'src/pt2/nevpt2/projected.h'
OUT = 'qrpasc'   # Fortran order of A3 and A3t
DUMMY = 'def'

# nevpt2_mat.cpp, the complete f loop.  Spin-free fac2 is 2.
# Destination, sign, V, ARDM4 with that V.
FOURTH = [
    ('amat3',   1, 'defa', 'pqrsdfec'),
    ('amat3',  -1, 'dcfe', 'pqrsdfae'),
    ('amat3',  -1, 'dsfe', 'pqredfac'),
    ('amat3t', -1, 'defa', 'pqsrdfec'),
    ('amat3t',  1, 'dcfe', 'pqsrdfae'),
    ('amat3t', -1, 'defs', 'pqerdfac'),
]
SPIN = [
    ('amat3t',  2, 'defa', 'ardm3', 'pqdfec', ('sr',)),
    ('amat3t', -2, 'dcfe', 'ardm3', 'pqdfae', ('sr',)),
    ('amat3t',  2, 'defs', 'ardm3', 'pqdfac', ('re',)),
]
# Two e-loop terms. SRDM3[pqrsde] = 2 delta_rs ARDM2[pqde] - ARDM3[pqsrde].
# Lowering these together with FOURTH exposes two existing rank-eight products.
THIRD = [
    ('amat3',   1, 'cdea', 'ardm3', 'pqrsde', ()),
    ('amat3t',  2, 'cdea', 'ardm2', 'pqde', ('rs',)),
    ('amat3t', -1, 'cdea', 'ardm3', 'pqsrde', ()),
]

# Each rule encodes (coefficient, lower tensor, interleaved positions, deltas).
# NEVPT2::compute_asrdm, ARDM4 minus normal Gamma4.
AUXILIARY = [
    (-1, 'ardm2', '0567',   ('12', '34')),
    (-1, 'ardm2', '0367',   ('14', '25')),
    ( 1, 'ardm3', '034567', ('12',)),
    ( 1, 'ardm3', '012567', ('34',)),
    ( 1, 'ardm3', '052367', ('14',)),
    ( 1, 'rdm3',  '012347', ('56',)),
    ( 1, 'rdm3',  '012745', ('36',)),
    ( 1, 'rdm3',  '072345', ('16',)),
]


def pairs(r):
    return [r[i:i + 2] for i in range(0, len(r), 2)]


def gram_corrections():
    """FCI::rdm34, normal Gamma4 minus the raw double-excitation Gram.

    Apply Wick expansion to two individually normal-ordered double excitations.
    Isolate Gamma4 by moving all lower orders to the opposite side.
    """
    def double(start):
        return [(True, str(start), start), (True, str(start + 2), start + 2),
                (False, str(start + 3), start + 2), (False, str(start + 1), start)]

    result = []
    for term in normal_order(double(0) + double(4)):
        tensor, = term.factors
        k = len(tensor.axes) // 2
        positions = ''.join(x+y for x, y in zip(tensor.axes[:k], tensor.axes[k:]))
        if k == 4:
            assert positions == '01234567' and term.scale == 1
            continue
        deltas = tuple(sorted(''.join(sorted(pair)) for pair in term.deltas))
        assert term.scale.denominator == 1
        result.append((-term.scale.numerator, tensor.name, positions, deltas))
    # Match FCI's order, including its two double contractions.
    return sorted(result, key=lambda row: ('1' in row[3][0], -len(row[3]), row[3]))


def project(v, r):
    """Orient a normal Gamma4, and only a normal Gamma4, for B.T @ Z."""
    # Simultaneous bra/ket transposition is valid for real diagonal states.
    # Search for the ordered double excitation (df,ec) inside the ket.
    for g, adjoint in [(v, False), (v[2:] + v[:2], True)]:
        d, e, f, a = g
        if set(g[:3]) != set(DUMMY):
            continue
        for cols in permutations(pairs(r)):
            w = ''.join(col[::-1] if adjoint else col for col in cols)
            if w[4:7] == d + f + e:
                assert set(w[:4] + a + w[-1]) == set(OUT)
                return g, w
    raise ValueError(f'no packed projection for {v}, {r}')


def expand_terms(include_third=True):
    terms = list(SPIN)
    projections = []
    normal = gram_corrections()
    for dest, sign, v, r in FOURTH:
        u, w = project(v, r)
        projections.append((dest, sign, w[:4] + u[3] + w[-1], u != v))
        # Reorient only Gamma4. The original integral order also multiplies
        # the Gram normal-order corrections, even for a transposed ket.
        for integrals, indices, rules in [(v, r, AUXILIARY), (v, w, normal)]:
            def pick(s):
                return ''.join(indices[int(i)] for i in s)
            for factor, tensor, positions, deltas in rules:
                terms.append((dest, sign * factor, integrals, tensor,
                              pick(positions), tuple(map(pick, deltas))))
    return projections, terms + THIRD if include_third else terms


def reduce_deltas(v, r, deltas):
    # Prefer free labels to summation labels. If two free labels coincide
    # the repeated dimension must be retained in the destination.
    axes = OUT + ''.join(i for i in DUMMY if i in v+r)
    idx = axes
    for x, y in deltas:
        i, j = idx[axes.index(x)], idx[axes.index(y)]
        if axes.index(i) > axes.index(j):
            i, j = j, i
        idx = idx.replace(j, i)
    sub = str.maketrans(axes, idx)
    assert set(idx) == set((v + r + OUT).translate(sub))
    return v.translate(sub), r.translate(sub), OUT.translate(sub)


def routes(terms, dual=False):
    """Identify common contractions up to dummy and output permutations."""
    groups = defaultdict(Counter)
    for dest, sign, v, name, r, deltas in terms:
        v, r, out = reduce_deltas(v, r, deltas)
        # Electron exchange always holds. In dual mode do not assume that
        # the DF factors are symmetric in their two orbital indices.
        # ARDMs are not normal ordered and do not admit pair interchange.
        a, b, c, d = v
        vs = [v, b+a+d+c] if dual else [v, c+d+a+b, b+a+d+c, d+c+b+a]
        rs = [r]
        if name.startswith('rdm'):
            rs = [''.join(pair[::step] for pair in perm)
                  for perm in permutations(pairs(r)) for step in [1, -1]]
        def variants():
            for eri in vs:
                for density in rs:
                    free = ''.join(dict.fromkeys(i for i in density + eri if i in OUT))
                    dummy = ''.join(dict.fromkeys(i for i in density + eri if i in DUMMY))
                    labels = 'ijklmn'[:len(free)] + 'uvw'[:len(dummy)]
                    ren = str.maketrans(free + dummy, labels)
                    yield ((name, eri.translate(ren), density.translate(ren)), out.translate(ren))
        key, route = min(variants())
        groups[key][dest, route] += sign
    return {k: {p: c for p, c in vals.items() if c}
            for k, vals in groups.items() if any(vals.values())}


def lower(terms):
    """Expose normal RDM permutation symmetry on the large, rank-six outputs.

    Terms restricted to a diagonal already cost less and use ARDM3 directly.
    The following is compute_asrdm's rank-three expansion in interleaved order.
    """
    for dest, sign, v, name, r, ds in terms:
        if name == 'ardm3' and len(set(reduce_deltas(v, r, ds)[2])) == 6:
            def pick(s):
                return ''.join(r[int(i)] for i in s)
            yield dest, sign, v, 'rdm3', r, ds
            yield dest, sign, v, 'ardm2', pick('0345'), ds + (pick('12'),)
            yield dest, sign, v, 'rdm2', pick('0125'), ds + (pick('34'),)
            yield dest, sign, v, 'rdm2', pick('0523'), ds + (pick('14'),)
        else:
            yield dest, sign, v, name, r, ds


def params(s):
    return ', '.join('std::size_t ' + i for i in s)


def arg(s):
    return ', '.join(s)


def addr(s):
    return f'index{len(s)}({arg(s)})'


def loop(s):
    return f'    loop{len(s)}(N, [&]({params(s)}) {{'


def add(dest, indices, sign, expr):
    op = '+=' if sign > 0 else '-='
    factor = '' if abs(sign) == 1 else f'{abs(sign)}.0 * '
    return f'      {dest}[{addr(indices)}] {op} {factor}{expr};'


def product_indices(v, r):
    free = ''.join(sorted(set(r + v) & set('ijklmn')))
    dummy = ''.join(sorted(set(r + v) & set('uvw')))
    assert len(free) in [4, 6]
    trace = v[1] == v[2] and v[1] in dummy and v[1] not in r
    return free, dummy.replace(v[1], '') if trace else dummy, trace


def cost(n, rows, l2_bytes=256*1024, threads=1):
    """Dense multiply-adds for equal CI row counts, ignoring pure additions."""
    if min(n, rows, threads, l2_bytes) <= 0:
        raise ValueError('expected positive orbital, CI row, cache and thread counts')
    p = n*n
    h = p*(p+1)//2
    threads = min(threads, p)
    capacity = max(p*p, min(n**6//threads, l2_bytes//16))
    _, terms = expand_terms()
    _, separate_terms = expand_terms(include_third=False)
    result = dict(nact=n, rows=rows, packed=h, triangular_gram_macs=rows*h*(h+1)//2,
                  full_rdm4_bytes=8*n**8, l2_bytes=l2_bytes, max_threads=threads,
                  panel_bytes_per_worker=8*capacity,
                  correction_scratch_bytes=8*(n**6+p*p+p+capacity*threads))
    for dual in (False, True):
        width = (1+dual)*p
        groups = routes(lower(terms), dual)
        def count(products, fused):
            macs = 0
            for (_, v, r), uses in products.items():
                free, dummy, _ = product_indices(v, r)
                # A trace outer product fused into the gather is evaluated
                # at each consumer, saving one full temporary write/read.
                copies = len(uses) if fused and not dummy else 1
                macs += copies*n**(len(free)+len(dummy))
            return macs
        # The previous implementation evaluated the e loop independently.
        separate = count(routes(lower(separate_terms), dual), False) + 2*n**8
        result['dual' if dual else 'single'] = dict(
            groups=len(groups), projection_bytes=8*h*width, weight_macs=rows*width*n**3,
            gram_macs=rows*width*h, correction_macs=count(groups, True), separate_macs=separate)
    return result


def layout(key):
    tensor, v, r = key
    free, dummy, trace = product_indices(v, r)
    density = r[::2] + r[1::2] if tensor.startswith('rdm') else r
    weights = v[0] + v[3] if trace else v
    rows = ''.join(i for i in density if i in free)
    cols = ''.join(i for i in weights if i in free)
    summed = ''.join(i for i in density if i in dummy)
    assert sorted(rows + cols) == list(free)
    assert sorted(summed) == list(dummy)
    assert sorted(cols + summed) == sorted(weights)
    return density, weights, rows, cols, summed


def dim(axes):
    return ['1', 'N', 'P', 'P*N', 'P*P', 'P*P*N'][len(axes)]


def offset(density, rows, summed):
    """Map a packed row/column into a source offset, copying a whole run."""
    if density == rows + summed:
        return '0', '[](std::size_t, std::size_t) { return 0; }'
    prefix = 0
    # Leave the K dimension whole. One input strip is at most N^4 values.
    while prefix < min(len(rows), 4-len(summed)) and density[prefix] == rows[prefix]:
        prefix += 1
    assert prefix > 0
    labels = {}
    for axes, base in [(rows[prefix:], 'row'), (summed, 'col')]:
        for k, axis in enumerate(axes):
            digit = base if k == 0 else '(' + base + ' / (' + dim(axes[:k]) + '))'
            labels[axis] = digit if k+1 == len(axes) else digit + ' % N'
    rhs = ' + '.join(f'({labels[i]})*({dim(density[:k])})'
                     for k, i in enumerate(density) if i in labels)
    return dim(rows[:prefix]), f'[=](std::size_t row, std::size_t col) {{ return {rhs}; }}'


def emit_product(key):
    tensor, _, _ = key
    density, weights, rows, cols, summed = layout(key)
    assert summed
    yield ''
    yield f'    // {tensor}[{density}] x V[{weights}] -> tmp[{rows + cols}]'
    trans = weights == cols + summed
    right = 'trace.get()' if len(weights) == 2 else 'ints2'
    if not trans and weights != summed + cols:
        yield loop(weights)
        yield f'      right[{addr(summed + cols)}] = ints2[{addr(weights)}];'
        yield '    });'
        right = 'right.get()'
    strip, pack = offset(density, rows, summed)
    yield f'    panel_product({dim(rows)}, {dim(cols)}, {dim(summed)}, {strip},'
    yield f'                  {tensor}, {right}, {str(trans).lower()}, tmp.get(), work, capacity,'
    yield f'                  {pack});'


def fuse_trace(key, uses):
    """Outer product: insert trace and RDM reads into the projection gather."""
    tensor, v, r = key
    free, dummy, trace = product_indices(v, r)
    assert trace and not dummy and len(free) == 6 and tensor == 'rdm2'
    for (dest, path), coeff in uses.items():
        labels = str.maketrans(path, OUT)
        i, j = v[0].translate(labels), v[3].translate(labels)
        src = (r[::2]+r[1::2]).translate(labels)
        yield add(dest, OUT, coeff, f'trace[{i} + N*{j}] * {tensor}[{addr(src)}]')


def emit_uses(key, uses):
    _, _, rows_in, cols_in, _ = layout(key)
    free = rows_in + cols_in
    # Gather by destination, binding repeated external labels to their first
    # occurrence. No overlapping writes within an OpenMP work-sharing loop.
    rows = defaultdict(list)
    for (dest, path), coeff in uses.items():
        out = ''.join(OUT[path.index(i)] for i in path)
        src = ''.join(OUT[path.index(i)] for i in free)
        rows[out].append(add(dest, out, coeff, f'tmp[{addr(src)}]'))
    for out, lines in rows.items():
        yield loop(''.join(dict.fromkeys(out)))
        yield from lines
        yield '    });'


def conditional(flag, lines):
    yield f'    if ({flag}) {{'
    for line in lines:
        yield '  ' + line if line else ''
    yield '    }'


def emit_group(key, single, dual):
    """Share the contraction and identical scatters between both paths."""
    if not single or not dual:
        yield from conditional('dual' if dual else '!dual',
                               [*emit_product(key), *emit_uses(key, single or dual)])
        return
    yield from emit_product(key)
    common = {k: c for k, c in single.items() if dual.get(k) == c}
    yield from emit_uses(key, common)
    for flag, uses in [('!dual', single), ('dual', dual)]:
        extra = {k: c for k, c in uses.items() if k not in common}
        if extra:
            yield from conditional(flag, emit_uses(key, extra))


def emit():
    projections, terms = expand_terms()
    groups = routes(lower(terms))
    dual = routes(lower(terms), dual=True)
    yield '''// Generated by tools/sequant_pass/nevpt2/generate.py. Do not edit.
// Real state-diagonal SC-NEVPT2. See the generator for index conventions.
#ifndef BAGEL_PT2_NEVPT2_PROJECTED_H
#define BAGEL_PT2_NEVPT2_PROJECTED_H

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <src/util/f77.h>
#ifdef HAVE_MKL_H
#include <src/util/parallel/thread_budget.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <unistd.h>
#endif

namespace bagel {
namespace nevpt2_projected {

// Cross builds may supply target values. The portable binary queries the
// running CPU's cache instead of specializing for the build host.
inline std::size_t l2_bytes() {
#ifdef BAGEL_NEVPT2_L2_BYTES
  static_assert(BAGEL_NEVPT2_L2_BYTES > 0, "L2 size must be positive");
  return BAGEL_NEVPT2_L2_BYTES;
#elif defined(__linux__) && defined(_SC_LEVEL2_CACHE_SIZE)
  const long bytes = sysconf(_SC_LEVEL2_CACHE_SIZE);
  if (bytes > 0) return static_cast<std::size_t>(bytes);
#endif
  return 256*1024;
}

#ifdef BAGEL_NEVPT2_GEMM_LATENCY_MACS
static_assert(BAGEL_NEVPT2_GEMM_LATENCY_MACS >= 0, "invalid GEMM latency");
constexpr std::size_t latency = BAGEL_NEVPT2_GEMM_LATENCY_MACS;
#else
constexpr std::size_t latency = 4096;
#endif

// The emitter supplies the strip length and compile-time index permutation.
// Each worker owns an M panel, packs it once, and contracts the full K with
// every output column. A zero strip selects the original, contiguous input.
template<class Offset>
inline void panel_product(std::size_t m, std::size_t n, std::size_t k, std::size_t strip,
                          const double* left, const double* right, bool trans, double* out,
                          double* work, std::size_t capacity, const Offset& offset) {
  std::size_t workers = 1;
#ifdef _OPENMP
  workers = omp_get_num_threads();
#endif
  const std::size_t unit = strip ? strip : 1;
  const std::size_t cache_rows = capacity / (k+n);
  const std::size_t balanced = (m+workers-1)/workers;
  const std::size_t step = std::max(unit, std::min(cache_rows, balanced)/unit*unit);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
  for (std::size_t base = 0; base < m; base += step) {
    const std::size_t rows = std::min(step, m-base);
    if (strip)
      for (std::size_t j = 0; j < k; ++j)
        for (std::size_t i = 0; i < rows; i += strip)
          std::copy_n(left + offset((base+i)/strip, j), strip, work + i + rows*j);
    const double* x = strip ? work : left+base;
    const std::size_t ld = strip ? rows : m;
    if (rows*n <= latency/k) {
      for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < rows; ++i) {
          double sum = 0.;
          for (std::size_t l = 0; l < k; ++l)
            sum += x[i+ld*l] * right[trans ? j+n*l : l+k*j];
          out[base+i+m*j] = sum;
        }
    } else {
      dgemm_("N", trans ? "T" : "N", rows, n, k, 1., x, ld, right,
             trans ? n : k, 0., out+base, m);
    }
  }
}
'''
    for rank in (4, 5, 6):
        axes = 'ijklmn'[:rank]
        yield 'template<class Body>'
        yield f'inline void loop{rank}(std::size_t N, const Body& body) {{'
        yield '#ifdef _OPENMP'
        yield '#pragma omp for collapse(2) schedule(static)'
        yield '#endif'
        for k, i in enumerate(axes[::-1]):
            yield '  ' * (k + 1) + f'for (std::size_t {i} = 0; {i} < N; ++{i})'
        yield '  ' * (rank + 1) + f'body({arg(axes)});'
        yield '}'
        yield ''
    yield '''// Add the e- and f-loop contributions in NEVPT2::compute_abcd.
// gram is B^T Z, packed as in FCI::rdm34. Other inputs use NEVPT2 member
// storage. All pointers are borrowed. Each thread reuses one packing panel.
// dual=true appends a second H*P block weighted by V[fa,de] instead of V[de,fa].
inline void add_two_electron(int nact, const double* gram, const double* ints2,
                             const double* rdm2, const double* rdm3,
                             const double* ardm2, const double* ardm3,
                             double* amat3, double* amat3t, bool dual = false) {
  if (nact <= 0) throw std::invalid_argument("invalid active dimension in NEVPT2 projection");
  const std::size_t N = nact;
  std::size_t elements = 1;
  for (int axis = 0; axis < 6; ++axis) {
    if (elements > std::numeric_limits<std::size_t>::max() / sizeof(double) / N)
      throw std::length_error("NEVPT2 projection size overflow");
    elements *= N;
  }
  const std::size_t P = N*N, H = P*(P+1)/2;
  if (P*P*N > std::numeric_limits<int>::max())
    throw std::length_error("NEVPT2 projection exceeds BLAS dimensions");
  int threads = 1;
#ifdef _OPENMP
  if (elements > latency) {
    const std::size_t useful = elements/std::max<std::size_t>(1, latency);
    threads = std::min<std::size_t>(omp_get_max_threads(), std::min(P, useful));
  }
#endif
  // Reserve half of L2 for the input/output panels. One contiguous strip
  // fits even with a small cache, and all panels together use at most N^6.
  const std::size_t capacity = std::max(P*P, std::min(elements/threads, l2_bytes()/(2*sizeof(double))));
  const std::unique_ptr<double[]> scratch(new double[capacity*threads]);
  const std::unique_ptr<double[]> right(new double[P*P]);
  const std::unique_ptr<double[]> tmp(new double[elements]);
  const std::unique_ptr<double[]> trace(new double[P]());
  const auto index4 = [N](std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
    return i + N*(j + N*(k + N*l));
  };
  const auto index6 = [N](std::size_t i, std::size_t j, std::size_t k,
                          std::size_t l, std::size_t m, std::size_t n) {
    return i + N*(j + N*(k + N*(l + N*(m + N*n))));
  };
  const double* reversed = dual ? gram + H*P : gram;
  const auto projection = [=](const double* data, std::size_t p, std::size_t q, std::size_t r,
                              std::size_t s, std::size_t a, std::size_t c) {
    const std::size_t x = q + N*p, y = s + N*r;
    const std::size_t lo = x < y ? x : y, hi = x < y ? y : x;
    return data[lo*(2*P - lo + 1)/2 + (hi - lo) + H*(a + N*c)];
  };
  for (std::size_t j = 0; j < N; ++j)
    for (std::size_t k = 0; k < N; ++k)
      for (std::size_t i = 0; i < N; ++i)
        trace[i + N*j] += ints2[index4(i, k, k, j)];
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) if (threads > 1)
#endif
  {
    double* work = scratch.get();
#ifdef _OPENMP
    work += capacity*omp_get_thread_num();
#ifdef HAVE_MKL_H
    thread_budget::ScopedMklLocalThreads serial_blas(1);
#endif
#endif'''
    yield loop(OUT)
    for dest, sign, labels, adjoint in projections:
        data = 'reversed' if adjoint else 'gram'
        yield add(dest, OUT, sign, f'projection({data}, {arg(labels)})')
    for key in list(groups):
        if not product_indices(*key[1:])[1]:
            assert dual[key] == groups[key]
            yield from fuse_trace(key, groups.pop(key))
            del dual[key]
    yield '    });'
    for key in dict.fromkeys([*groups, *dual]):
        yield from emit_group(key, groups.get(key, {}), dual.get(key, {}))
    yield '''  }
}

} // namespace nevpt2_projected
} // namespace bagel
#endif
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='only compare with the checked-in header')
    mode.add_argument('--cost', type=int, nargs=2, metavar=('NACT', 'ROWS'),
                      help='print dense contraction counts without writing a header')
    parser.add_argument('--l2-bytes', type=int, default=256*1024, help='target L2 size for --cost')
    parser.add_argument('--threads', type=int, default=1, help='active CPU workers for --cost')
    options = parser.parse_args()
    if options.cost:
        print(json.dumps(cost(*options.cost, options.l2_bytes, options.threads), indent=2))
        return
    code = '\n'.join(emit())
    if options.check:
        if OUTPUT.read_text() != code:
            raise SystemExit(f'{OUTPUT.name} must be regenerated')
    else:
        OUTPUT.write_text(code)


if __name__ == '__main__':
    main()
