#!/usr/bin/env python3
"""Compare the generated C++11 correction with direct spin-free CI moments."""

import ctypes
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nevpt2 import generate


def bind(directory, flags=(), wrapper=None, arrays=8):
    lib = Path(directory) / 'test_projected.so'
    # The project BLAS wrapper only needs the generated config for feature flags.
    (Path(directory) / 'bagel_config.h').touch()
    wrapper = wrapper or r'''
#include <src/pt2/nevpt2/projected.h>
extern "C" void apply(int n, const double* g, const double* v,
                      const double* d2, const double* d3, const double* e2, const double* e3,
                      double* a, double* b, bool dual) {
  bagel::nevpt2_projected::add_two_electron(n, g, v, d2, d3, e2, e3, a, b, dual);
}
'''
    omp = ['-fopenmp'] if os.getenv('OMP_NUM_THREADS') else []
    subprocess.run([os.getenv('CXX', 'c++'), '-std=c++11', '-O2', '-Wall', '-Wextra', '-Werror',
                    *omp, *flags, '-x', 'c++', '-shared', '-fPIC', '-isystem', str(generate.OUTPUT.parents[3]),
                    '-I', str(directory), '-o', str(lib), '-', '-lblas'], input=wrapper, text=True, check=True)
    apply = ctypes.CDLL(str(lib)).apply
    apply.argtypes = [ctypes.c_int] + [np.ctypeslib.ndpointer(dtype=np.float64,
                                                              flags='F_CONTIGUOUS')] * arrays + [ctypes.c_bool]
    apply.restype = None
    return apply


def operators(n, nalpha, nbeta):
    """Spin-summed E[p,q] in a full fixed-(Nalpha,Nbeta) determinant basis."""
    determinants = [sum(1 << i for i in a + b)
                    for a in combinations(range(n), nalpha)
                    for b in combinations(range(n, 2*n), nbeta)]
    rows = {bits: i for i, bits in enumerate(determinants)}
    op = np.zeros((n, n, len(rows), len(rows)))
    for bits, col in rows.items():
        for spin in (0, n):
            for q in range(n):
                src = 1 << (q + spin)
                if not bits & src:
                    continue
                reduced = bits ^ src
                for p in range(n):
                    dst = 1 << (p + spin)
                    if not reduced & dst:
                        crossings = bin(bits & (src-1)).count('1') + bin(reduced & (dst-1)).count('1')
                        op[p, q, rows[reduced | dst], col] += (-1)**crossings
    return op


def contract(expr, *args):
    return np.einsum(expr, *args, optimize=True)


def moments(n, na, nb, dual=False):
    rng = np.random.default_rng(87 + 10*na + n)
    e = operators(n, na, nb)
    ci = rng.normal(size=e.shape[-1])
    ci /= np.linalg.norm(ci)
    delta = np.eye(n)
    one = contract('pqIJ,J->pqI', e, ci)
    two = contract('pqIJ,rsJ->pqrsI', e, one)
    ardm2 = contract('qpI,rsI->pqrs', one, one)
    ardm3 = contract('qpI,rsdfI->pqrsdf', one, two)
    normal = two - contract('qr,psI->pqrsI', delta, one)
    rdm2 = contract('I,pqrsI->prqs', ci, normal)
    rdm3 = (contract('qpI,rsdfI->prdqsf', one, normal)
            - contract('qr,pdsf->prdqsf', delta, rdm2)
            - contract('qd,prfs->prdqsf', delta, rdm2))

    # B[I,{df,ec}] in packed Fortran pair order, then independently build Z.
    df = rng.normal(scale=0.2, size=(2*n+1, n, n))
    if not dual:
        df += df.transpose(0, 2, 1)
    v = contract('Qxz,Qyw->xyzw', df, df)
    i, j = np.triu_indices(n*n)
    b = normal[i % n, i // n, j % n, j // n]
    z = contract('defa,dfecI->acI', v, normal)
    gram = contract('hI,acI->hac', b, z)
    if dual:
        # Pair exchange still holds, but bra/ket reversal does not.
        assert np.max(np.abs(v - v.transpose(2, 3, 0, 1))) > 1e-3
        zt = contract('fade,dfecI->acI', v, normal)
        gram = np.stack([gram, contract('hI,acI->hac', b, zt)], axis=-1)

    # Plain operator products.  Keep the CI resolution between the two
    # pairs, so even the reference avoids an eight-orbital-index tensor.
    # Hole-pair bra = 2 delta_rs <psi|E_pq - <psi| E_pq E_sr.
    hole = 2 * contract('rs,qpI->rsqpI', delta, one) - two
    a3 = (contract('defa,srqpI,dfecI->qrpasc', v, two, two)
          - contract('dcfe,srqpI,dfaeI->qrpasc', v, two, two)
          - contract('dsfe,erqpI,dfacI->qrpasc', v, two, two))
    a3t = (contract('defa,rsqpI,dfecI->qrpasc', v, hole, two)
           - contract('dcfe,rsqpI,dfaeI->qrpasc', v, hole, two)
           + contract('defs,reqpI,dfacI->qrpasc', v, hole, two))
    a3 += contract('cdea,pqrsde->qrpasc', v, ardm3)
    a3t += contract('cdea,rsqpI,deI->qrpasc', v, hole, one)
    return [np.asfortranarray(x) for x in (gram, v, rdm2, rdm3, ardm2, ardm3)], (a3, a3t)


class TestProjected(unittest.TestCase):
    def test_cost(self):
        model = generate.cost(12, 226512)
        self.assertEqual(model['packed'], 10440)
        self.assertEqual(model['dual']['projection_bytes'], 24053760)
        self.assertEqual(model['dual']['correction_macs'], 2532363264)
        self.assertEqual(model['dual']['separate_macs'], 2523405312 + 2 * 12**8)
        for mode in ('single', 'dual'):
            self.assertEqual(model[mode]['separate_macs'] - model[mode]['correction_macs'],
                             2 * 12**8 - 3 * 12**6)
        self.assertEqual(generate.cost(12, 10, 64, 4)['panel_bytes_per_worker'], 8*12**4)
        self.assertEqual(generate.cost(12, 10, 2**30, 4)['panel_bytes_per_worker'], 2*12**6)
        for name in ('weight_macs', 'gram_macs', 'projection_bytes'):
            self.assertEqual(model['dual'][name], 2 * model['single'][name])
        with self.assertRaises(ValueError):
            generate.cost(0, 5)

    def test_regenerate(self):
        self.assertEqual(generate.OUTPUT.read_text(), '\n'.join(generate.emit()))

    def test_reduction(self):
        projections, terms = generate.expand_terms()
        self.assertEqual(len(projections), 6)
        self.assertEqual(len(generate.gram_corrections()), 6)
        # Every access must map to the same six axes with no residual sum.
        self.assertTrue(all(sorted(path) == sorted(generate.OUT)
                            for _, _, path, _ in projections))
        self.assertEqual(sum(adj for _, _, _, adj in projections), 3)
        groups = generate.routes(generate.lower(terms))
        self.assertEqual(len(groups), 18)
        self.assertEqual(len(generate.routes(generate.lower(terms), dual=True)), 22)
        self.assertLessEqual(max(len(set(v + r)) for _, v, r in groups), 8)

    def test_moments(self):
        with tempfile.TemporaryDirectory() as temp:
            apply = bind(temp)
            cases = [(1, 1, 1), (2, 1, 1), (3, 2, 1), (4, 2, 2),
                     (4, 3, 2), (4, 4, 4), (6, 2, 2)]
            for n, na, nb, dual in [(n, a, b, mode) for n, a, b in cases
                                    for mode in (False, True) if not mode or n > 1]:
                with self.subTest(n=n, na=na, nb=nb, dual=dual):
                    args, reference = moments(n, na, nb, dual)
                    initial = 0.125
                    outputs = [np.full((n,)*6, initial, order='F') for _ in reference]
                    apply(n, *args, *outputs, dual)
                    for actual, exact in zip(outputs, reference):
                        np.testing.assert_allclose(actual, initial + exact, atol=5e-13, rtol=1e-13)

    def test_target_settings(self):
        # Odd panel dimensions with a one-strip budget, once for each
        # arithmetic route. Retain the original direct-operator tolerance.
        args, reference = moments(5, 2, 2, True)
        for latency in (0, 10**9):
            with self.subTest(latency=latency), tempfile.TemporaryDirectory() as temp:
                apply = bind(temp, ['-DBAGEL_NEVPT2_L2_BYTES=64',
                                    f'-DBAGEL_NEVPT2_GEMM_LATENCY_MACS={latency}'])
                outputs = [np.zeros_like(x, order='F') for x in reference]
                apply(5, *args, *outputs, True)
                for actual, exact in zip(outputs, reference):
                    np.testing.assert_allclose(actual, exact, atol=5e-13, rtol=1e-13)


if __name__ == '__main__':
    unittest.main()
