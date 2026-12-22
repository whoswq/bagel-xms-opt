import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools.gpu.bench.__main__ import main
from tools.gpu.bench.cases import base, CASES, DEFAULT
from tools.gpu.bench.prepare import PRECISIONS, job


class Inputs(TestCase):
    def test_all_methods(self):
        for name in DEFAULT:
            for method in ('rhf', 'casscf', 'xms-caspt2', 'sc-nevpt2', 'mrci'):
                a, b = (job(name, method, ['energy'], k)['bagel'] for k in ('cpu', 'gpu'))
                self.assertTrue(a[1].pop('compensated_df'))
                self.assertTrue(b[0].pop('gpu')['enabled'])
                self.assertEqual(a[:4], b[:4])
                if method == 'xms-caspt2':
                    for row in (a[-1], b[-1]):
                        self.assertEqual(row['thresh'], 1.e-10)
                        self.assertEqual(row['shift'], .2)
                    self.assertTrue(b[-1]['smith_opt']['reuse_df'])
                if method == 'sc-nevpt2':
                    self.assertEqual(a[-1]['istate'], b[-1]['istate'])
                    self.assertEqual(b[-1]['nevpt2_opt']['backend'], 'cuda')
                if method == 'mrci':
                    self.assertEqual(a[-1], b[-1])
                    self.assertTrue(b[-1]['qrot'])

    def test_precision_profiles(self):
        self.assertEqual(PRECISIONS, ('fast', 'accurate', 'fp64'))
        retired = {'reference_metric', 'metric_inverse', 'trial_fp32', 'iteration_moduli',
                   'response_moduli', 'cumulative_recovery'}
        def keys(value):
            if isinstance(value, dict):
                yield from value
                for item in value.values():
                    yield from keys(item)
            elif isinstance(value, list):
                for item in value:
                    yield from keys(item)
        for name in DEFAULT:
            for method in ('rhf', 'casscf', 'xms-caspt2', 'sc-nevpt2', 'mrci'):
                tasks = ['energy', 'gradient', 'nac'] if method in ('casscf', 'xms-caspt2') else ['energy']
                gpu = job(name, method, tasks, 'gpu')
                cpu = job(name, method, tasks, 'cpu')
                self.assertEqual(gpu['bagel'][0]['gpu']['precision'], 'fast')
                fields = list(keys(gpu))
                self.assertEqual(fields.count('precision'), 1)
                self.assertFalse(any(k in retired or k.startswith(('ozaki', 'adaptive_')) for k in fields))
                for precision in PRECISIONS:
                    gpu['bagel'][0]['gpu']['precision'] = precision
                    self.assertEqual(job(name, method, tasks, 'gpu', precision=precision), gpu)
                    self.assertEqual(job(name, method, tasks, 'cpu', precision=precision), cpu)

    def test_removed_precision_modes(self):
        for mode in ('ozaki18', 'ozaki14', 'ozaki18-iter14', 'ozaki18-casiter14',
                     'ozaki18/18/14', 'auto', 'reference', 'FP64'):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                job('dz', 'casscf', ['energy'], 'gpu', precision=mode)

    def test_no_threshold_derivation(self):
        data = base('watertz')
        del data['bagel'][1]['thresh']
        data['bagel'][-1]['thresh'] = 4.e-9
        with patch('tools.gpu.bench.prepare.base', return_value=data):
            spec = job('watertz', 'xms-caspt2', ['gradient'], 'gpu')
        self.assertNotIn('thresh', spec['bagel'][1])
        cas = spec['bagel'][-1]['method'][0]
        self.assertEqual(cas['thresh'], 4.e-9)
        self.assertEqual(cas['zthresh'], 1.e-10)
        self.assertEqual(cas['smith']['thresh'], 1.e-10)

    def test_derivatives(self):
        for method in ('xms-caspt2', 'casscf'):
            for tasks in (['gradient'], ['nac'], ['energy','gradient','nac']):
                spec = job('dz', method, tasks, 'gpu', precision='fp64', reuse_df=False)
                opt = spec['bagel'][0]['gpu']
                self.assertEqual(opt['precision'], 'fp64')
                self.assertNotIn('ozaki2', opt)
                self.assertFalse(opt['reuse_cas_df'])
                force = spec['bagel'][-1]
                self.assertEqual(len(force['grads']), len(set(tasks)-{'energy'}))
                cas = force['method'][0]
                self.assertNotIn('nclosed', cas)
                self.assertEqual(cas['casscf_opt']['gpu'], dict(response=True))
                if method == 'xms-caspt2':
                    self.assertFalse(cas['smith_opt']['reuse_df'])
        with self.assertRaises(ValueError):
            job('ox', 'mrci', ['nac'], 'gpu')

    def test_prepare_never_launches(self):
        with TemporaryDirectory() as tmp, patch('subprocess.Popen') as launch:
            out = Path(tmp)/'new'
            main(['prepare', '--output', str(out), '--method', 'xms-caspt2', '--cases', 'oxirane',
                  'dz', '--tasks', 'energy', 'gradient', 'nac', '--backend', 'gpu'])
            self.assertEqual(len(list(out.glob('*.json'))), 2)
            self.assertEqual(json.loads((out/'dz-gpu.json').read_text())['bagel'][-1]['title'], 'forces')
            _, _, guess, force = json.loads((out/'oxirane-gpu.json').read_text())['bagel']
            cas = force['method'][0]
            self.assertEqual((guess['nelec'], guess['nact'], cas['nstate']), (6, 8, 3))
            self.assertEqual(cas['csf_table'], 'cas6-8.bgcsf')
            self.assertEqual(CASES['oxirane']['csf'], 1176)
            launch.assert_not_called()
