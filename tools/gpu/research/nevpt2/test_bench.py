"""Regression checks for the molecular audit. No GPU or archived data needed."""
import unittest

import bench
import pipeline


def record(delta=0.):
    return ('NEVPT2_RESULT backend=reference state=0 nclosed=1 nact=2 nvirt=3 naux=4 '
            f'ref=-1 corr={-.5 + delta} total={-1.5 + delta} sectors={-.5 + delta},0,0,0,0,0,0,0 '
            'seconds=2 rdm=.25 fock=.25 df=.25 active=.25 external=1 primed=0')


class TestBench(unittest.TestCase):
    def test_pipeline_repeats_and_gaps(self):
        row = bench.parse_result(record(), 'reference', 0)
        row.update(threads=4, roots=[-1., -.9], rhf=-.8, wall=5., molecule=0., hf=1.,
                   active_guess=0., casscf=2.)
        drift = dict(row, roots=[-1.+.75e-9, -.9-.75e-9])
        result = pipeline.compare_runs([row, drift], [row, row])
        self.assertFalse(result['errors'])
        self.assertEqual(result['accuracy']['cas_gaps']['accuracy'], 'over_target')
        self.assertEqual(result['accuracy']['sectors']['checked'], 24)
        self.assertEqual(result['accuracy']['gaps']['checked'], 0)
        with self.assertRaises(ValueError):
            pipeline.compare_runs([row], [row, row])
        with self.assertRaises(ValueError):
            pipeline.compare_runs([row], [dict(row, threads=1)])

    def test_pipeline_routes(self):
        gemm = dict(ozaki='2', fp64='1', probes='1', rejected='0', abs_fallback='0', ratio='2.')
        data = dict(gram=dict(rows=10), handoff=dict(store='device', host_ao='0', vi_download='0',
                    retained_bytes='64'), external_gemm=dict(gemm, error='1e-15'),
                    gram_device=dict(gemm, err_e15='1', tile='5', bytes='64', h2d='8',
                                     d2h='8', device_csf='1'))
        pipeline.check_routes(data, 'auto')
        with self.assertRaises(ValueError):
            pipeline.check_routes(data, 'off')
        for key, field, value in [('handoff', 'host_ao', '1'), ('gram_device', 'tile', '11'),
                                  ('external_gemm', 'probes', '0'), ('external_gemm', 'error', 'nan')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                pipeline.check_routes({**data, key: {**data[key], field: value}}, 'auto')

    def test_gap(self):
        def row(delta):
            return bench.parse_result(record(delta), 'reference', 0)
        rows = {('reference', 0): {0: row(0.), 1: row(0.)},
                ('blocked', 0): {0: row(-.75e-9), 1: row(.75e-9)}}
        errors = []
        stats = bench.compare(rows, ['blocked'], [0, 1], 1, errors)
        self.assertEqual(stats['total']['failed'], 0)
        self.assertEqual(stats['gaps']['failed'], 1)
        self.assertEqual(stats['gaps']['accuracy'], 'over_target')
        self.assertFalse(errors)

    def test_invalid(self):
        for text in ('', record() + '\n' + record(), record().replace('=0 ', '=1 ', 1),
                     record().replace('=2 ', '=nan '), record().replace('0,0,0', '0,0'),
                     record().replace('corr=-0.5', 'corr=-0.4')):
            with self.subTest(text=text), self.assertRaises(ValueError):
                bench.parse_result(text, 'reference', 0)
        with self.assertRaises(ValueError):
            bench.parse_result(record(), 'cuda', 0)

    def test_secondary_baseline(self):
        rows = {(name, 0): {0: bench.parse_result(record(d), 'reference', 0)}
                for name, d in [('reference', 0.), ('projected', 2.e-9), ('cuda', 2.e-9)]}
        errors = []
        stats = bench.compare(rows, ['projected', 'cuda'], [0], 1, errors, 'projected')
        self.assertEqual(stats['total']['checked'], 1)
        self.assertEqual(stats['sectors']['checked'], 8)
        self.assertEqual(errors, [])
        stats = bench.compare(rows, ['cuda'], [0], 1, errors)
        self.assertEqual(stats['total']['accuracy'], 'over_target')
        self.assertFalse(errors)
        rows['cuda', 0][0] = bench.parse_result(record(1e-4), 'reference', 0)
        bench.compare(rows, ['cuda'], [0], 1, errors)
        self.assertTrue(errors)

    def test_execution_proof(self):
        text = record().replace('reference', 'cuda')
        gram = 'NEVPT2_GRAM basis=csf rows=3 tile=2 packed=10 cols=8\n'
        cuda = 'NEVPT2_CUDA tile=2 bytes=1000 resident=0\n'
        self.assertEqual(bench.parse_result(gram+cuda+text, 'cuda', 0)['gram']['rows'], 3)
        for log in (text, gram+text, cuda+text, 'NEVPT2_FALLBACK\n'+gram+cuda+text):
            with self.assertRaises(ValueError):
                bench.parse_result(log, 'cuda', 0)
        with self.assertRaises(ValueError):
            bench.parse_result(gram+text.replace('cuda', 'projected'), 'projected', 0, True)
        with self.assertRaises(ValueError):
            bench.parse_result(gram+cuda+text, 'cuda', 0, True)
        checks = ''.join(f'NEVPT2_CHECK name={name} frobenius=1e-15 tolerance=1e-12 abs_fallback=0\n'
                         for name in ('rdm3', 'hrdm2', 'A3', 'A3t'))
        row = bench.parse_result(gram+cuda+checks+text, 'cuda', 0, True)
        self.assertEqual(row['checks']['A3']['abs_fallback'], 0)
        with self.assertRaises(ValueError):
            bench.parse_result(gram+cuda+checks.replace('1e-15', '1e-8')+text, 'cuda', 0, True)

    def test_preparation(self):
        for name in bench.DEFAULT:
            data, cas = bench.preparation(name)
            self.assertTrue(data['bagel'][1]['compensated_df'])
            self.assertNotIn('gpu', data['bagel'][0])
            self.assertEqual(data['bagel'][-1]['title'], 'save_ref')
            self.assertTrue(cas['csf_table'])
            self.assertIn('gpu', bench.preparation(name, True)[0]['bagel'][0])


if __name__ == '__main__':
    unittest.main()
