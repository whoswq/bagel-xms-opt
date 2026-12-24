import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools.gpu.bench.__main__ import main
from tools.gpu.bench.cases import DEFAULT
from tools.gpu.bench.prepare import job
from tools.gpu.bench.workflows import plans, inspect, check_exports, differences


class Workflows(TestCase):
    def test_standard_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)/'plans'
            with patch('tools.gpu.bench.workflows.run') as launch:
                self.assertEqual(main(['workflows', 'prepare', '--root', str(root), '--cases', *DEFAULT]), 0)
                launch.assert_not_called()
            self.assertEqual(len(list(root.glob('*/*.json'))), 8 * 7 * 3)
            for tag, precision, method, tasks in plans():
                for case in DEFAULT:
                    actual = json.loads((root/tag/f'{case}-gpu.json').read_text())
                    self.assertEqual(actual, job(case, method, tasks, 'gpu', precision=precision))
                    blocks = actual['bagel']
                    if len(tasks) > 1:
                        self.assertEqual([g['title'] for g in blocks[-1]['grads']],
                                         ['force', 'nacme'][:len(tasks)-1])
                    else:
                        self.assertNotEqual(blocks[-1]['title'], 'forces')

    def test_missing_run_and_wrong_plan(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'fast-rhf-e'
            path.mkdir()
            plan = dict(method='rhf', tasks=['energy'], precision_schema=2, precision='fp64', jobs=[])
            (path/'plan.json').write_text(json.dumps(plan))
            result = inspect(root, ['watertz'])
            self.assertEqual(len(result['errors']), 21)
            self.assertIn('Unexpected run plan', result['errors'][0])
            self.assertFalse(result['accepted'])
            self.assertFalse((path/'summary.json').exists())

    def test_exports(self):
        data = dict(energies={'casscf': [-2., -1.], 'xms': [-2.1, -1.2]}, vectors={})
        with TemporaryDirectory() as directory:
            root = Path(directory)
            check_exports(root, data)
            data['vectors']['gradient'] = [1., 2., 3.00000000001]
            (root/'ENERGY.out').write_text('-2.1000000000\n-1.2000000000\n')
            with self.assertRaisesRegex(ValueError, 'Missing'):
                check_exports(root, data)
            export = '0 1 2\n0 1.0000000000 2.0000000000 3.0000000000\n'
            (root/'FORCE_1.out').write_text(export)
            check_exports(root, data)
            nac = root/'NACME_0_1.out'
            nac.write_text(export)
            with self.assertRaisesRegex(ValueError, 'unexpected'):
                check_exports(root, data)
            data['vectors']['nac'] = data['vectors']['gradient']
            check_exports(root, data)
            for bad in ('0 1 2\n', export.replace('0 1.', '1 1.'), export.replace('3.0000000000', 'nan')):
                nac.write_text(bad)
                with self.assertRaisesRegex(ValueError, 'NACME'):
                    check_exports(root, data)

    def test_one_missing_case_preserves_other_result(self):
        tag = 'fast-rhf-e'
        plan = dict(method='rhf', tasks=['energy'], precision_schema=2, precision='fast')
        row = dict(case='fulvene', backend='gpu', driver='bagel', sample=1, path='gpu/fulvene-1',
                   execution='completed', convergence='converged', solver_errors=[], vectors={},
                   coverage={'stages': {'rhf': 'cuda'}})
        with TemporaryDirectory() as directory, patch('tools.gpu.bench.workflows.sample') as parse:
            data = {tag: dict(plan=plan, samples=[row])}
            report = inspect(Path(directory), ['watertz', 'fulvene'], measured=data)
            parse.assert_not_called()
            self.assertIn('fast-rhf-e/watertz', report['errors'][0])
            self.assertEqual(len(report['samples']), 1)
            self.assertEqual(report['samples'][0]['exports'], 'log_only')

    def test_shared_observables(self):
        single = dict(energies={'casscf': [-2., -1.]}, vectors={'gradient': [0., 1., 0.]})
        joint = dict(single, vectors={'gradient': [0., 1.00000001, 0.], 'nac': [2., 1., 0.]})
        result = differences(single, joint)
        self.assertEqual(set(result), {'casscf', 'gradient'})
        self.assertEqual(result['gradient']['accuracy'], 'within_target')
        self.assertGreater(result['gradient']['error'], 0.)
