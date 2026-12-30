"""Input, convergence and fallback checks. No solver binary required."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

from .__main__ import GPU_MODES, SUITE, batch_deck, compare, deck, diagnostics, main, parse, valid
from .compare_cc3 import paired


class Benchmark(unittest.TestCase):
    args = SimpleNamespace(device_mib=None, host_mib=None)
    log = """
  RHF_THRESH scf=1e-11 overlap=1e-10
  RHF_RESULT energy=-1.0 residual=2e-12 iterations=9
CC_DIM o=5 v=14 q=93 frozen=0
CC_RESULT method=ccsd(t) backend=gpu triples=gpu precision=fp64 converged=1 iterations=11 hf=-1 corr=-0.2 et=-0.01 total=-1.21 transform_s=0.2 ccsd_s=0.4 triples_s=0.12 o=5 v=14
"""

    def result(self, log):
        row = dict(requested='fp64', timing={}, accuracy={})
        parse(row, log, deck('hf', 'fp64', self.args))
        return row

    def test_same_physical_model(self):
        self.assertEqual(len(set(SUITE['default'])), 8)
        for case in SUITE['cases']:
            cpu = deck(case, 'cpu', self.args)['bagel']
            self.assertFalse(cpu[2].pop('gpu'))
            for mode in GPU_MODES:
                gpu = deck(case, mode, self.args)['bagel']
                self.assertNotIn('gpu', gpu[0])
                self.assertTrue(gpu[2].pop('gpu'))
                self.assertEqual(gpu[2].pop('precision'), mode)
                self.assertEqual(gpu, cpu)

    def test_precision_check(self):
        self.assertTrue(valid(self.result(self.log)))
        self.assertFalse(valid(self.result(self.log.replace('precision=fp64', 'precision=fast'))))
        self.assertFalse(valid(self.result(self.log.replace('precision=fp64', ''))))

    def test_batch_inputs(self):
        args = SimpleNamespace(**vars(self.args), cases=['co2', 'watertz'])
        for mode in ['cpu', *GPU_MODES]:
            batch = batch_deck(args, mode)
            self.assertTrue(batch['cc_batch'])
            self.assertEqual(batch['bagel'], deck('co2', mode, args)['bagel'] + deck('watertz', mode, args)['bagel'])

    def test_cc3_feedback(self):
        args = SimpleNamespace(**vars(self.args), cc3=True)
        spec = deck('hf', 'fp64', args)
        default = deck('hf', 'fp64', self.args)
        default['bagel'][2]['title'] = 'cc3'
        self.assertEqual(spec, default)
        log = self.log.replace('ccsd(t)', 'cc3').replace('et=-0.01 total=-1.21', 'et=0 total=-1.2')
        log = log.replace('ccsd_s=', 'cc3_s=').replace('triples_s=', 'feedback_s=')
        log += 'CC3_ROUTE backend=gpu group=2 arithmetic=fp64 triples=120 workspace_bytes=1024\n'
        log += 'CC3_SEARCH fp32_steps=0 verification=fp64\n'

        def parsed(text):
            row = dict(requested='fp64', timing={}, accuracy={})
            parse(row, text, spec)
            return row

        self.assertTrue(valid(parsed(log)))
        counted = log.replace('fp32_steps=0', 'fp32_steps=0 fp64_steps=11 rechecks=0')
        self.assertTrue(valid(parsed(counted)))
        for malformed in (counted.replace('fp64_steps=11', 'fp64_steps=10'),
                          counted.replace('rechecks=0', 'rechecks=1')):
            with self.assertRaises(ValueError):
                parsed(malformed)
        self.assertEqual(parsed(log)['timing'], dict(transform_s=.2, cc3_s=.4, feedback_s=.12))
        for key, value in [('et=0', 'et=-0.01'), ('triples=120', 'triples=0'),
                           ('fp32_steps=0', 'fp32_steps=2'), ('verification=fp64', 'verification=fp32'),
                           ('feedback_s=0.12', 'feedback_s=0'), ('cc3_s=0.4', 'cc3_s=0.1'),
                           ('workspace_bytes=1024', 'workspace_bytes=0'), ('triples=gpu', 'triples=cpu')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                parsed(log.replace(key, value))
        fallback = log.split('CC3_SEARCH')[0].replace('=gpu', '=cpu')
        self.assertFalse(valid(parsed(fallback)))
        with self.assertRaisesRegex(ValueError, 'CPU CC3'):
            parsed(log.replace('=gpu', '=cpu'))
        empty = log.split('CC3_ROUTE')[0].replace('o=5', 'o=1').replace('triples=gpu', 'triples=skipped')
        self.assertTrue(valid(parsed(empty.replace('feedback_s=0.12', 'feedback_s=0'))))
        spec = deck('hf', 'fast', args)
        tensor = (log.replace('precision=fp64', 'precision=fast')
                  .replace('group=2 arithmetic=fp64', 'group=1 arithmetic=int8_split')
                  .replace('fp32_steps=0', 'fp32_steps=7 fp64_steps=1 reused_steps=2 tensor_steps=1'))
        tensor += 'CC3_TENSOR selected=1\n'

        def mixed(text):
            row = dict(requested='fast', timing={}, accuracy={})
            parse(row, text, spec)
            return row

        self.assertTrue(valid(mixed(tensor)))
        for key, value in [('fp64_steps=1', 'fp64_steps=0'), ('reused_steps=2', 'reused_steps=3'),
                           ('int8_split', 'fp64'), ('selected=1', 'selected=0')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                mixed(tensor.replace(key, value))

    def test_cc3_options(self):
        for flag in ('--ccsd-only', '--tiled'):
            with patch('sys.argv', ['ccbench', '--cc3', '--prepare', flag]), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main()

    def test_cc3_pairs(self):
        with TemporaryDirectory() as tmp:
            cc3, baseline = Path(tmp)/'cc3', Path(tmp)/'control'
            for root in (cc3, baseline):
                active = root == cc3
                job = root/'fp64'/'hf-1'
                job.mkdir(parents=True)
                plan = dict(cases=['hf'], backend=['fp64'], repeat=1, cc3=active,
                            ccsd_only=False, batch=False, tiled=False)
                env = dict(platform='linux', affinity=[0], gpu='one', builds={})
                row = self.result(self.log)
                row.update(case='hf', sample=1, execution='completed', thread_settings={})
                if active:
                    row['method'] = 'cc3'
                    row['energies'].update(total=-1.22, corr=-.22, et=0.)
                row['timing']['wall_s'] = 2. if active else 1.
                spec = deck('hf', 'fp64', SimpleNamespace(**vars(self.args), cc3=active))
                (job/'input.json').write_text(json.dumps(spec))
                (root/'plan.json').write_text(json.dumps(plan))
                (root/'environment.json').write_text(json.dumps(env))
                (root/'report.json').write_text(json.dumps(dict(runs=[row])))
            pair = paired(cc3, baseline)['pairs'][0]
            self.assertEqual(pair['wall_ratio'], 2.)
            self.assertAlmostEqual(pair['cc3_minus_ccsd_t_eh'], -.01)
            spec['bagel'][2]['thresh'] *= 10.
            (job/'input.json').write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, 'Different inputs'):
                paired(cc3, baseline)
            row['coverage'] = 'mismatch'
            (baseline/'report.json').write_text(json.dumps(dict(runs=[row])))
            with self.assertRaisesRegex(ValueError, 'Unusable'):
                paired(cc3, baseline)

    def test_ccsd_only_prepare(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            for batch in (False, True):
                root = Path(tmp)/str(batch)
                cli = ['ccbench', '--prepare', '--ccsd-only', '--cases', 'hf', 'co2', '--output', str(root)]
                if batch:
                    cli.extend(['--batch', '--tiled'])
                with patch('sys.argv', cli):
                    self.assertEqual(main(), 0)
                for mode in ('cpu', *GPU_MODES):
                    paths = ['batch.json'] if batch else ['hf.json', 'co2.json']
                    blocks = [b for path in paths for b in json.loads((root/mode/path).read_text())['bagel'][2::3]]
                    self.assertEqual([b['title'] for b in blocks], ['ccsd', 'ccsd'])
                    for b in blocks:
                        self.assertEqual(b['gpu'], mode != 'cpu')
                        self.assertEqual(b.get('precision', 'cpu'), mode)
                        self.assertEqual(b.get('storage') == 'tiled', batch)
        self.assertEqual(deck('hf', 'cpu', self.args)['bagel'][2]['title'], 'ccsd(t)')

    def test_rejects_unknown_precision(self):
        cli = ['ccbench', '--prepare', '--backend', 'fp32']
        with patch('sys.argv', cli), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            main()
        self.assertIn('invalid choice', err.getvalue())

    def test_ccsd_only_coverage(self):
        args = SimpleNamespace(**vars(self.args), ccsd_only=True)
        log = self.log.replace('method=ccsd(t)', 'method=ccsd').replace('triples=gpu', 'triples=skipped')
        log = log.replace('et=-0.01 total=-1.21', 'et=0 total=-1.2')
        with self.assertRaisesRegex(ValueError, 'Unexpected CC method'):
            self.result(log)
        for mode in ('cpu', *GPU_MODES):
            for tiled in (False, True):
                args.tiled = tiled
                spec = deck('hf', mode, args)
                backend = 'cpu' if mode == 'cpu' else ('hybrid' if tiled else 'gpu')
                profile = spec['bagel'][2].get('precision', 'fp64')
                result = log.replace('backend=gpu', 'backend='+backend).replace('precision=fp64', 'precision='+profile)
                if tiled:
                    result = result.replace('o=5 v=14\n', 'o=5 v=14 storage=tiled\n')
                    if mode != 'cpu':
                        result += 'CC_WIDE_ROUTE stage=ccsd gpu_tiles=2\n'

                def check(text):
                    row = dict(requested=mode, timing={}, accuracy={})
                    parse(row, text, spec)
                    self.assertEqual(row['method'], 'ccsd')
                    return valid(row)

                self.assertTrue(check(result))
                self.assertFalse(check(result.replace('triples=skipped', 'triples='+backend)))
                self.assertFalse(check(result.replace('et=0 total=-1.2', 'et=-0.01 total=-1.21')))
                self.assertFalse(check(result.replace('backend='+backend, 'backend=other')))
                self.assertFalse(check(result.replace('precision='+profile, 'precision=wrong')))
                if tiled and mode != 'cpu':
                    self.assertFalse(check(result.replace('gpu_tiles=2', 'gpu_tiles=0')))

    def test_tiled_evidence(self):
        args = SimpleNamespace(**vars(self.args), tiled=True)
        self.assertNotIn('nitrobenzene', SUITE['default'])
        mol, hf, cc = deck('nitrobenzene', 'fp64', args)['bagel']
        self.assertEqual((mol['basis'], len(mol['geometry'])), ('cc-pvdz', 14))
        self.assertEqual((hf['title'], cc['title'], cc['storage']), ('hf', 'ccsd(t)', 'tiled'))
        job = deck('hf', 'fp64', args)
        self.assertEqual(job['bagel'][2]['scratch_dir'], '.')
        log = self.log.replace('=gpu', '=hybrid').replace('precision=fp64', 'precision=fp64 storage=tiled')
        for stages, match in [(['ccsd'], False), (['ccsd', 'triples'], True)]:
            row = dict(requested='fp64', timing={}, accuracy={})
            evidence = ''.join(f'CC_WIDE_ROUTE stage={s} gpu_tiles=3\n' for s in stages)
            parse(row, log + evidence, job)
            self.assertEqual(valid(row), match)

    def test_diagnostics(self):
        stats = diagnostics("""
CC_PRECISION stage=setup moduli=14 probes=2 rejected=1 int8_calls=1 native_calls=4 max_error=3e-12
CC_PRECISION stage=iteration moduli=18 probes=3 rejected=1 int8_calls=2 native_calls=3
CC_CUDA device=0 ccsd_bytes=1000 handoff=1 h2d=1200 d2h=40
CCSD_T_PROBE moduli=20 mixed_ms=6.1 probes=2 rejected=0 max_error=1e-16
CCSD_T_TRIAL group=3 direct_ms=4.2 grouped_ms=4.5 padded=12 selected=0
CCSD_T_ROUTE backend=cuda order=ijkabc mode=resident registers=96 local_bytes=0
""")
        self.assertEqual(stats['precision_counts'], dict(probes=5, rejected=2, int8_calls=3, native_calls=7))
        self.assertEqual(stats['precision_stages'][0]['max_error'], 3.e-12)
        self.assertEqual(stats['cuda'][0]['h2d'], 1200)
        self.assertEqual(stats['triples_trials'][0]['selected'], 0)
        self.assertEqual(stats['triples_probes'][0]['moduli'], 20)
        self.assertEqual(stats['triples_routes'][0]['order'], 'ijkabc')

    def test_wide_precision(self):
        stats = diagnostics("""
CC_WIDE_LADDER mode=gram resident_residual=1 rows=512 ov_pairs=1 local32=1 shared_bytes=200000
CC_WIDE_PRECISION moduli=14 probes=1 rejected=0 int8_calls=10 native_calls=2 released_bytes=64 row_splits=2
CC_WIDE_PRECISION moduli=18 probes=2 rejected=1 int8_calls=3 native_calls=4
""")
        self.assertEqual(stats['precision_counts'], dict(probes=3, rejected=1, int8_calls=13, native_calls=6))
        self.assertEqual(stats['wide_precision'][0]['row_splits'], 2)
        self.assertEqual(stats['wide_ladder'][0]['mode'], 'gram')
        self.assertEqual(stats['wide_ladder'][0]['shared_bytes'], 200000)
        self.assertNotIn('nitrobenzene', SUITE['default'])
        args = SimpleNamespace(**vars(self.args), tiled=True, ccsd_only=True)
        mol, _, cc = deck('nitrobenzene', 'fast', args)['bagel']
        self.assertEqual(len(mol['geometry']), 14)
        self.assertEqual((cc['title'], cc['precision'], cc['storage']), ('ccsd', 'fast', 'tiled'))

    def test_fallback_preserves_accuracy(self):
        row = self.result(self.log.replace('triples=gpu', 'triples=cpu'))
        compare(row, self.result(self.log), 'other')
        self.assertEqual(row['accuracy']['other']['et']['error'], 0.)
        self.assertFalse(valid(row))

    def test_skip_triples(self):
        log = self.log.replace('triples=gpu', 'triples=skipped').replace('et=-0.01 total=-1.21', 'et=0 total=-1.2')
        self.assertFalse(valid(self.result(log)))
        self.assertTrue(valid(self.result(log.replace('o=5', 'o=1'))))

    def test_bad_records(self):
        for log in (self.log + self.log, self.log.replace('total=-1.21', 'total=-1.22'),
                    self.log.replace('corr=-0.2', 'corr=nan'), self.log.replace('q=93 frozen=0', 'q=93 frozen=1'),
                    self.log.replace('converged=1', 'converged=0'), self.log.replace('2e-12', '1e-8')):
            with self.subTest(log=log), self.assertRaises(ValueError):
                self.result(log)

    def test_unconverged_solver(self):
        row = dict(requested='cpu')
        with self.assertRaisesRegex(ValueError, 'did not converge'):
            parse(row, 'ERROR: EXCEPTION RAISED: CCSD did not converge', {})
        self.assertFalse(row['convergence'])
