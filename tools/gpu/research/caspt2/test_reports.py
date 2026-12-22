"""Offline checks of published XMS runs, independent of CUDA and the raw logs."""
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import median
import unittest

import bench
from check_results import FALLBACK, check_device, check_df, check_pipeline, matches_saved, records


ROOTS = {'fulvene': 3, 'oxirane': 3, 'ox': 8, 'dz': 5}


@unittest.skipUnless(os.getenv("BAGEL_XMS_ARCHIVE"), "historical reports require BAGEL_XMS_ARCHIVE")
class ReportTests(unittest.TestCase):
    def cases(self, label, names):
        path = Path(os.environ['BAGEL_XMS_ARCHIVE']) / label / 'results.json'
        data = json.loads(path.read_text())
        self.assertEqual(data['failed'], 0)
        self.assertEqual(data['tolerance_Eh'], bench.TOL)
        self.assertEqual(set(data['cases']), set(names))
        for name, case in data['cases'].items():
            self.assertFalse(case['errors'])
            self.assertEqual(case['failed'], 0)
            for record in case['runs'].values():
                run = record.get('xms', record)
                self.assertTrue(run['converged'])
                self.assertEqual(len(run['states_Eh']), ROOTS[name])
                self.assertEqual(run['gaps_Eh'], [b-a for a, b in combinations(run['states_Eh'], 2)])
                self.assertEqual(len(run['final_residuals']), ROOTS[name])
                self.assertTrue(all(0 <= x < bench.THRESH for x in run['final_residuals']))
        return data['cases']

    def compare(self, ref, run, saved):
        self.assertEqual(run['iters'], ref['iters'])
        diff = bench.compare(ref, run)
        self.assertTrue(matches_saved(diff, saved))
        for key in ('states', 'gaps'):
            self.assertEqual(diff[key]['failed'], 0)

    def test_archive_verification(self):
        before = self.cases('df-check', ROOTS)
        after = self.cases('review-check', ROOTS)
        for name, case in after.items():
            ref, gpu = (case['runs'][tag] for tag in ('cpu.0', 'resident.0'))
            self.compare(ref, gpu, case['comparisons']['resident.0'])
            for tag, run in case['runs'].items():
                self.assertEqual(run['states_Eh'], before[name]['runs'][tag]['states_Eh'])
            check_device(gpu, gram=True, verify=True, residual=True, extended=True)
            check_df(gpu, verify=True, ozaki='check')

    def test_archive_performance(self):
        for name, case in self.cases('df-perf', ROOTS).items():
            ref = case['runs']['previous.0']
            for label in ('previous', 'resident'):
                samples = []
                for i in range(3):
                    tag = f'{label}.{i}'
                    run = case['runs'][tag]
                    samples.append(run['seconds']['smith'])
                    check_device(run, name in ('ox', 'dz'), False, residual=True)
                    if label == 'resident':
                        check_df(run, verify=False)
                    if run is not ref:
                        self.compare(ref, run, case['comparisons'][tag])
                self.assertEqual(median(samples), case['medians'][label]['seconds']['smith'])

    def test_independent_references(self):
        opts = dict(reuse_df=True, gpu_verify=True, ozaki='check')
        for case in self.cases('review-flow', ['fulvene', 'ox']).values():
            cpu, gpu = (case['runs'][k] for k in ('cpu', 'gpu'))
            self.assertTrue(case['raw_eri_checked'])
            self.assertEqual(gpu['eri']['failed'], 0)
            self.assertTrue(all(row['failed'] == 0 for row in case['checks'].values()))
            self.compare(cpu['xms'], gpu['xms'], case['xms'])
            check_pipeline(gpu['xms'], opts)

    def test_continuous_runs(self):
        for label, names, third in [('df-times', ['fulvene', 'ox'], 'upload'), ('df-times-dz', ['dz'], 'auto')]:
            for case in self.cases(label, names).values():
                ref = case['runs']['previous.0']['xms']
                for route in ('previous', 'reuse', third):
                    opts = dict(gpu_df=route == 'upload', reuse_df=route in ('reuse', 'auto'),
                                ozaki='auto' if route == 'auto' else 'off')
                    samples = []
                    for i in range(3):
                        tag = f'{route}.{i}'
                        run = case['runs'][tag]['xms']
                        samples.append(run['seconds']['smith'])
                        check_pipeline(run, opts)
                        if run is not ref:
                            self.compare(ref, run, case['comparisons'][tag]['xms'])
                    self.assertEqual(median(samples), case['medians'][route]['smith'])

    def test_solver_and_integral_fallbacks(self):
        for label in ('budget', 'partial', 'nocard', 'no_cuda'):
            name = 'ox' if label == 'partial' else 'fulvene'
            case = self.cases('df-' + label, [name])[name]
            run = case['runs']['resident.0']
            self.compare(case['runs']['cpu.0'], run, case['comparisons']['resident.0'])
            reason = 'budget' if label == 'partial' else label
            check_device(run, label == 'budget', label != 'partial', residual=True, fallback=reason)
            for kind in ('FOCK', 'K2EXT'):
                lines = records(run, kind)
                if label == 'no_cuda':
                    self.assertFalse(lines)
                    continue
                self.assertEqual(len(lines), 1)
                active = label == 'partial' and kind == 'FOCK'
                self.assertEqual(lines[0]['backend'], 'cuda' if active else 'cpu')
                self.assertEqual(lines[0]['reason'], 'none' if active else FALLBACK[reason])
                if kind == 'K2EXT':
                    self.assertEqual(lines[0]['device_factors'], '1' if label == 'partial' else '0')


class SyntheticReports(unittest.TestCase):
    def test_missing_or_changed_roots(self):
        ref = dict(states_Eh=[-2., -1.], gaps_Eh=[1.], displayed_residuals=[[1.e-10], [1.e-11]])
        self.assertEqual(bench.compare(ref, ref)['states']['failed'], 0)
        run = dict(ref, states_Eh=[-2., -.99], gaps_Eh=[1.01])
        self.assertEqual(bench.compare(ref, run)['gaps']['failed'], 1)
        with self.assertRaisesRegex(ValueError, 'inconsistent number'):
            bench.compare(ref, dict(run, states_Eh=[-2.]))


if __name__ == '__main__':
    unittest.main()
