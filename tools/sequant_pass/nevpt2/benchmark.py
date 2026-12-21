#!/usr/bin/env python3
"""Benchmark only the dual A3/A3t two-electron diagrams on synthetic tensors."""

import argparse
import json
from statistics import median
import tempfile
from time import perf_counter

import numpy as np

from test_projected import bind, generate as g


def scalar():
    """Rebuild the earlier e loop and unfused scalar f graph for timing."""
    projections, terms = g.expand_terms(include_third=False)
    groups = g.routes(g.lower(terms), dual=True)
    yield r'''
#include <src/pt2/nevpt2/projected.h>
using namespace bagel::nevpt2_projected;
extern "C" void apply(int nact, const double* gram, const double* ints2,
                      const double* rdm2, const double* rdm3, const double* ardm2,
                      const double* ardm3, const double* srdm3, double* amat3, double* amat3t, bool) {
  const std::size_t N = nact, P = N*N, H = P*(P+1)/2;
  std::unique_ptr<double[]> tmp(new double[P*P*P]), trace(new double[P]());
  const auto index4 = [N](std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
    return i + N*(j + N*(k + N*l));
  };
  const auto index6 = [N](std::size_t i, std::size_t j, std::size_t k,
                          std::size_t l, std::size_t m, std::size_t n) {
    return i + N*(j + N*(k + N*(l + N*(m + N*n))));
  };
  const auto projection = [=](const double* data, std::size_t p, std::size_t q, std::size_t r,
                              std::size_t s, std::size_t a, std::size_t c) {
    const std::size_t x = q+N*p, y = s+N*r, l = std::min(x,y);
    return data[l*(2*P-l+1)/2 + std::max(x,y)-l + H*(a+N*c)];
  };
  for (std::size_t i=0; i<N; ++i)
    for (std::size_t j=0; j<N; ++j)
      for (std::size_t k=0; k<N; ++k)
        trace[i+N*j] += ints2[index4(i,k,k,j)];
#ifdef _OPENMP
#pragma omp parallel if (N>=6)
#endif
  {
    loop6(N, [&](std::size_t q, std::size_t r, std::size_t p,
                 std::size_t a, std::size_t s, std::size_t c) {
      for (std::size_t d=0; d<N; ++d)
        for (std::size_t e=0; e<N; ++e) {
          const double v = ints2[index4(c,d,e,a)];
          amat3[index6(q,r,p,a,s,c)] += v*ardm3[index6(p,q,r,s,d,e)];
          amat3t[index6(q,r,p,a,s,c)] += v*srdm3[index6(p,q,r,s,d,e)];
        }
    });'''
    yield g.loop(g.OUT)
    for dest, sign, labels, adjoint in projections:
        data = 'gram+H*P' if adjoint else 'gram'
        yield g.add(dest, g.OUT, sign, f'projection({data}, {g.arg(labels)})')
    yield '    });'
    for (name, v, r), uses in groups.items():
        physical = r[::2]+r[1::2] if name.startswith('rdm') else r
        free, dummy, trace = g.product_indices(v, r)
        weight = f'trace[{v[0]}+N*{v[3]}]' if trace else f'ints2[{g.addr(v)}]'
        yield g.loop(free)
        yield '      double sum = 0.;'
        for i in dummy:
            yield f'      for (std::size_t {i}=0; {i}<N; ++{i})'
        yield f'        sum += {weight}*{name}[{g.addr(physical)}];'
        yield f'      tmp[{g.addr(free)}] = sum;'
        yield '    });'
        paths = {}
        for (dest, path), coeff in uses.items():
            out = ''.join(g.OUT[path.index(i)] for i in path)
            src = ''.join(g.OUT[path.index(i)] for i in free)
            paths.setdefault(out, []).append(g.add(dest, out, coeff, f'tmp[{g.addr(src)}]'))
        for out, updates in paths.items():
            yield g.loop(''.join(dict.fromkeys(out)))
            yield from updates
            yield '    });'
    yield '  }\n}'


def synthetic(n):
    """Respect pair permutations and reversal of normal densities, not N-representability."""
    rng = np.random.default_rng(n+812)
    pair = rng.normal(size=(n,n))
    pair = (pair + pair.T)*.125
    eye = np.eye(n)
    product = np.einsum
    d2 = product('pq,rs->prqs', pair, pair)
    d3 = product('pq,rs,de->prdqse', pair, pair, pair)
    a2 = d2.transpose(0,2,1,3) + product('qr,ps->pqrs', eye, pair)
    a3 = (d3.transpose(0,3,1,4,2,5) + product('qr,psde->pqrsde', eye, a2)
          + product('sd,prqe->pqrsde', eye, d2) + product('qd,pres->pqrsde', eye, d2))
    s3 = 2*product('rs,pqde->pqrsde', eye, a2) - a3.transpose(0,1,3,2,4,5)
    df = rng.normal(size=(2*n,n,n))*.05
    v = product('Qxz,Qyw->xyzw', df, df)
    gram = rng.normal(size=(n*n*(n*n+1)//2,n*n,2))
    return [np.asfortranarray(x) for x in (gram, v, d2, d3, a2, a3, s3)]


def measure(n, repeat, baseline, optimized):
    args = synthetic(n)
    outputs = [[np.empty((n,)*6, order='F') for _ in range(2)] for _ in range(2)]
    times = [[], []]
    for sample in range(repeat+1):
        for i in ((0,1) if sample%2 == 0 else (1,0)):
            for x in outputs[i]:
                x.fill(.125)
            func, data = (baseline, args) if i == 0 else (optimized, args[:-1])
            start = perf_counter()
            func(n, *data, *outputs[i], True)
            seconds = perf_counter() - start
            if sample:
                times[i].append(seconds)
        if sample == 0:
            checks = []
            norm = np.linalg.norm
            for x, y in zip(*outputs):
                diff = norm(x-y)
                relative = 1.e-12*max(norm(x), norm(y))
                if not np.isfinite(relative+diff) or diff > max(relative, 1.e-12):
                    raise ArithmeticError(f'failed tensor check at n={n}, Frobenius error {diff}')
                checks.append(dict(frobenius=diff, tolerance=max(relative,1.e-12),
                                   abs_fallback=int(diff > relative)))
    return dict(n=n, scalar_s=times[0], optimized_s=times[1], checks=checks,
                median_scalar_s=median(times[0]), median_optimized_s=median(times[1]),
                speedup=median(times[0])/median(times[1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--n', type=int, nargs='+', default=[6,8,10,12])
    parser.add_argument('--l2-bytes', type=int)
    parser.add_argument('--latency-macs', type=int)
    opt = parser.parse_args()
    if min(opt.n + [opt.repeat]) <= 0:
        parser.error('positive dimensions and repeat count required')
    flags = []
    if opt.l2_bytes is not None:
        flags.append(f'-DBAGEL_NEVPT2_L2_BYTES={opt.l2_bytes}')
    if opt.latency_macs is not None:
        flags.append(f'-DBAGEL_NEVPT2_GEMM_LATENCY_MACS={opt.latency_macs}')
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        src = '\n'.join(scalar())
        before = bind(a, wrapper=src, arrays=9)
        after = bind(b, flags)
        print(json.dumps([measure(n, opt.repeat, before, after) for n in opt.n], indent=2))
