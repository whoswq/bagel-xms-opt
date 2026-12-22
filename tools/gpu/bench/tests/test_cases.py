from unittest import TestCase

from tools.gpu.bench.cases import base, CASES, DEFAULT, INPUTS, select


class Cases(TestCase):
    def test_scope(self):
        self.assertEqual(len(DEFAULT), 8)
        self.assertEqual(set(CASES) - set(DEFAULT), {'dz14', 'dpp16'})
        self.assertEqual({p.parent.name for p in INPUTS.glob('*/input.json')}, set(CASES))
        self.assertEqual(len(select(None, 'casscf', ['energy'], 'both')), 16)
        for name, driver in [('dz14', 'wide'), ('dpp16', 'guga')]:
            self.assertEqual(CASES[name]['driver'], driver)
            self.assertEqual(select([name], 'casscf', ['energy'], 'both'), [(name, 'gpu')])
            with self.assertRaises(ValueError):
                select([name], 'casscf', ['energy'], 'cpu')
            with self.assertRaises(ValueError):
                select(['dz', name], 'casscf', ['energy'], 'gpu')
            with self.assertRaises(ValueError):
                select([name], 'xms-caspt2', ['energy'], 'gpu')

    def test_stilbenes(self):
        a, b = (base(k)['bagel'] for k in ('dz', 'dz14'))
        self.assertEqual(a[:2], b[:2])
        self.assertEqual(a[2]['targets'], b[2]['targets'])
        self.assertNotEqual(a[2]['nact'], b[2]['nact'])
