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
        args = SimpleNamespace(gpu_binary=Path('/bin/true'), wide_probe=None)
        self.assertEqual(binary(args, 'dz14', 'gpu'), args.gpu_binary.resolve())
        self.assertEqual(driver_for(args, 'dz14'), 'bagel')
        args.wide_probe = Path('/bin/false')
        self.assertEqual(driver_for(args, 'dz14'), 'wide')
        self.assertEqual(binary(args, 'dz14', 'gpu'), args.wide_probe.resolve())
        self.assertEqual(binary(args, 'dz', 'gpu'), args.gpu_binary.resolve())

    def test_stilbenes(self):
        a, b = (base(k)['bagel'] for k in ('dz', 'dz14'))
        self.assertEqual(a[:2], b[:2])
        self.assertEqual(a[2]['targets'], b[2]['targets'])
        self.assertNotEqual(a[2]['nact'], b[2]['nact'])
