from unittest import TestCase

from tools.gpu.bench.cases import base, CASES, DEFAULT, INPUTS, select


class Cases(TestCase):
    def test_scope(self):
        self.assertEqual(len(DEFAULT), 8)
        self.assertEqual(set(CASES) - set(DEFAULT), {'dz14', 'dpp16'})
        self.assertEqual({p.parent.name for p in INPUTS.glob('*/input.json')}, set(CASES))
        self.assertEqual(len(select(None, 'casscf', ['energy'], 'both')), 16)
        for name, driver in [('dz14', 'bagel'), ('dpp16', 'guga')]:
            self.assertEqual(CASES[name]['driver'], driver)
            self.assertEqual(select([name], 'casscf', ['energy'], 'both'), [(name, 'gpu')])
            with self.assertRaises(ValueError):
                select([name], 'casscf', ['energy'], 'cpu')
            with self.assertRaises(ValueError):
                select(['dz', name], 'casscf', ['energy'], 'gpu')
            with self.assertRaises(ValueError):
                select([name], 'xms-caspt2', ['energy'], 'gpu')

    def test_driver_selection(self):
        from pathlib import Path
        from types import SimpleNamespace
        from tools.gpu.bench.run import binary, driver_for
        args = SimpleNamespace(gpu_binary=Path('/bin/true'), wide_probe=None, method='casscf')
        self.assertEqual(binary(args, 'dz14', 'gpu'), args.gpu_binary.resolve())
        self.assertEqual(driver_for(args, 'dz14'), 'bagel')
        args.wide_probe = Path('/bin/false')
        self.assertEqual(driver_for(args, 'dz14'), 'wide')
        self.assertEqual(binary(args, 'dz14', 'gpu'), args.wide_probe.resolve())
        self.assertEqual(binary(args, 'dz', 'gpu'), args.gpu_binary.resolve())
        args.method = 'xms-caspt2'
        with self.assertRaises(ValueError):
            driver_for(args, 'dz14')

    def test_capacity_job(self):
        from tools.gpu.bench.prepare import job
        tasks = ['energy', 'gradient', 'nac']
        args = ['xms-caspt2', tasks, 'gpu']
        self.assertEqual(select(['dz14'], *args), [('dz14', 'gpu')])
        for cases in (['dz14', 'dz'], ['dpp16']):
            with self.assertRaises(ValueError):
                select(cases, *args)
        for mode in ('both', 'cpu'):
            with self.assertRaises(ValueError):
                select(['dz14'], *args[:2], mode)
        blocks = job('dz14', *args)['bagel']
        self.assertEqual(blocks[:3], base('dz14')['bagel'][:3])
        self.assertEqual(blocks[-1]['grads'], job('dz', *args)['bagel'][-1]['grads'])
        self.assertEqual(blocks[-1]['method'][0]['nstate'], 3)

    def test_stilbenes(self):
        a, b = (base(k)['bagel'] for k in ('dz', 'dz14'))
        self.assertEqual(a[:2], b[:2])
        self.assertEqual(a[2]['targets'], b[2]['targets'])
        self.assertNotEqual(a[2]['nact'], b[2]['nact'])
