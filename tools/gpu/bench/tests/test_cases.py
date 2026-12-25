from unittest import TestCase

from tools.gpu.bench.cases import base, CASES, DEFAULT, INPUTS, select


class Cases(TestCase):
    def test_scope(self):
        self.assertEqual(len(DEFAULT), 8)
        self.assertEqual(set(CASES) - set(DEFAULT), {'dz14', 'dpp16', 'li3_sa2'})
        self.assertEqual({p.parent.name for p in INPUTS.glob('*/input.json')}, set(CASES) | {'li3'})
        self.assertEqual(len(select(None, 'casscf', ['energy'], 'both')), 16)
        for name, driver in [('dz14', 'bagel'), ('dpp16', 'bagel')]:
            self.assertEqual(CASES[name]['driver'], driver)
            self.assertEqual(select([name], 'casscf', ['energy'], 'both'), [(name, 'gpu')])
            with self.assertRaises(ValueError):
                select([name], 'casscf', ['energy'], 'cpu')
            with self.assertRaises(ValueError):
                select(['dz', name], 'casscf', ['energy'], 'gpu')

    def test_capacity_energy(self):
        from tools.gpu.bench.prepare import job
        args = ('xms-caspt2', ['energy'], 'gpu')
        self.assertEqual(select(['dz14'], *args), [('dz14', 'gpu')])
        blocks = job('dz14', *args)['bagel']
        self.assertEqual(blocks[:4], job('dz14', 'casscf', ['energy'], 'gpu')['bagel'])
        self.assertEqual([b['title'] for b in blocks], ['molecule', 'hf', 'active_guess', 'casscf', 'smith'])
        expected = job('dz', *args)['bagel'][-1]
        self.assertEqual(blocks[-1], dict(expected, csf_table=blocks[3]['csf_table']))
        for mode in ('both', 'cpu'):
            with self.assertRaises(ValueError):
                select(['dz14'], *args[:2], mode)
        with self.assertRaises(ValueError):
            select(['dz14', 'dz'], *args)
        with self.assertRaises(ValueError):
            select(['dz14'], args[0], ['energy', 'gradient'], 'gpu')
        large = job('dpp16', *args)['bagel']
        self.assertEqual(large[3]['nstate'], 5)
        self.assertEqual(large[-1], dict(expected, csf_table=large[3]['csf_table']))
        self.assertTrue(large[0]['gpu']['csf'])
        self.assertTrue(large[0]['gpu']['reuse_cas_df'])
        self.assertEqual(large[0]['gpu']['precision'], 'fast')
        with self.assertRaises(ValueError):
            job('dpp16', *args, precision='accurate')
        with self.assertRaises(ValueError):
            select(['dz14', 'dpp16'], *args)

    def test_optional_table_audit(self):
        from tempfile import TemporaryDirectory
        from tools.gpu.bench.prepare import job, PRECISION_SCHEMA
        from tools.gpu.bench.report import audit_input
        plan = dict(precision_schema=PRECISION_SCHEMA, precision='fast', reuse_df=True,
                    method='xms-caspt2', tasks=['energy'])
        row = dict(case='dpp16', driver='bagel', backend='gpu')
        with TemporaryDirectory() as folder:
            spec = job('dpp16', 'xms-caspt2', ['energy'], 'gpu', tables=folder)
            audit_input(spec, plan, row, {})
            spec['bagel'][3]['csf_table'] = '/different.bgcsf'
            with self.assertRaises(ValueError):
                audit_input(spec, plan, row, {})
            with self.assertRaises(FileNotFoundError):
                job('dz14', 'xms-caspt2', ['energy'], 'gpu', tables=folder)
        row['case'] = 'dz14'
        with self.assertRaises(ValueError):
            audit_input(job('dz14', 'xms-caspt2', ['energy'], 'gpu'), plan, row, {})
        row.update(case='dpp16', driver='guga')
        original = base('dpp16')
        original['bagel'][0]['gpu'].update(csf=False, reuse_cas_df=False)
        audit_input(original, dict(plan, method='casscf'), row, {})

    def test_driver_selection(self):
        from pathlib import Path
        from types import SimpleNamespace
        from tools.gpu.bench.run import binary, driver_for
        args = SimpleNamespace(gpu_binary=Path('/bin/true'), wide_probe=None, method='casscf')
        self.assertEqual(binary(args, 'dz14', 'gpu'), args.gpu_binary.resolve())
        self.assertEqual(driver_for(args, 'dz14'), 'bagel')
        self.assertEqual(driver_for(args, 'dpp16'), 'bagel')
        self.assertEqual(binary(args, 'dpp16', 'gpu'), args.gpu_binary.resolve())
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
