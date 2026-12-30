"""Check EOM deck generation and the audit of paired CPU/CUDA logs."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import eom_gap
from .cases import CASES, DEFAULT, base
from .eom import compare, deck, dimensions, main, parse


LOG = """
  RHF_THRESH scf=1e-11 overlap=1e-08
  RHF_RESULT energy=-100 residual=4e-12 iterations=10
CC_DIM o=15 v=93 q=558 frozen=6
CC_ITER step=12 corr=-0.5 delta=-5e-12 norm=2e-9
EOM_CUDA device=0 bytes=12345 h2d=50 d2h=25
CC_RESULT method=eom-ccsd backend=gpu triples=skipped precision=fp64 converged=1 iterations=12 hf=-100 corr=-0.5 et=0 total=-100.5 transform_s=0.1 ccsd_s=0.4 triples_s=0 o=15 v=93
EOM_ROOT root=1 omega=0.1 total=-100.4 residual=1e-10
EOM_ROOT root=2 omega=0.2 total=-100.3 residual=5e-9
EOM_RESULT backend=gpu converged=1 precision=fp64 nroots=2 iterations=8 matvecs=18 eom_s=0.6
"""


def cc3_log(backend='gpu', single=False):
    history = '\n'.join(f'CC_ITER step={k} corr=-0.5 delta=-5e-12 norm=2e-9' for k in range(1, 12))
    log = (LOG.replace('CC_ITER step=12', history + '\nCC_ITER step=12')
           .replace('eom-ccsd', 'eom-cc3').replace('triples=skipped', 'triples=gpu')
           .replace('ccsd_s=0.4 triples_s=0', 'cc3_s=0.4 feedback_s=0.3')
           .replace('EOM_RESULT ', 'EOM_RESULT verification=fp64 '))
    log += 'CC3_ROUTE backend=gpu arithmetic=fp64 triples=3360 workspace_bytes=1024\n'
    log += 'EOM_CC3 backend=gpu actions=8 feedback_bytes=4096 verification=fp64\n'
    if backend == 'gpu':
        log += 'CC3_SEARCH fp32_steps=0 fp64_steps=12 reused_steps=0 rechecks=0 verification=fp64\n'
    else:
        log = '\n'.join(line for line in log.replace('gpu', 'cpu').splitlines()
                        if not line.startswith('EOM_CUDA'))
    if single:
        log = '\n'.join(line for line in log.replace('nroots=2', 'nroots=1').splitlines()
                        if 'root=2 ' not in line)
    return log


class CC3Benchmark(unittest.TestCase):
    def test_cc3_decks_and_plan(self):
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(main(['plan', '--cc3']), 0)
        plans = json.loads(out.getvalue())
        self.assertEqual(plans['watertz']['triples'], 60)
        self.assertEqual(plans['watertz']['nroots'], 4)
        self.assertIn('ovvv', plans['naphthalene']['oversized'])
        for name in DEFAULT:
            self.assertEqual(plans[name]['storage'], 'dense')
            self.assertNotIn('ovvv_strip_occ', plans[name])
            for mode in ('cpu', 'gpu'):
                expected = deck(name, mode, gpu_precision='fast')
                expected['bagel'][2]['title'] = 'eom-cc3'
                self.assertEqual(deck(name, mode, gpu_precision='fast', cc3=True), expected)

    def test_cc3_actual_and_fallback(self):
        for mode in ('cpu', 'gpu'):
            log = cc3_log(mode)
            run = parse(log, 'fulvene', mode, cc3=True)
            self.assertEqual(run['coverage'], 'matched')
            self.assertTrue(run['convergence'])
            self.assertEqual(run['actual']['cc3']['ordered_triples'], 3360)
            self.assertEqual(run['actual']['eom']['actions'], 8)
            self.assertEqual(run['actual']['eom']['feedback_bytes'], 4096)
            self.assertEqual(run['timing'], dict(transform_s=0.1, cc3_s=0.4, feedback_s=0.3, eom_s=0.6))
            self.assertFalse(parse(log.replace('5e-9', '2e-8'), 'fulvene', mode, cc3=True)['convergence'])
        self.assertEqual(parse(cc3_log('cpu'), 'fulvene', 'gpu', cc3=True)['coverage'], 'mismatch')
        partial = (cc3_log().replace('EOM_CC3 backend=gpu', 'EOM_CC3 backend=cpu')
                   .replace('EOM_RESULT verification=fp64 backend=gpu', 'EOM_RESULT verification=fp64 backend=cpu'))
        self.assertEqual(parse(partial, 'fulvene', 'gpu', cc3=True)['coverage'], 'mismatch')
        with self.assertRaises(ValueError):
            parse(cc3_log(), 'fulvene', 'gpu')
        with self.assertRaises(ValueError):
            parse(LOG, 'fulvene', 'gpu', cc3=True)

    def test_cc3_work_and_verification(self):
        log = cc3_log()
        for marker in ('CC3_ROUTE', 'CC3_SEARCH', 'EOM_CC3'):
            line = next(s for s in log.splitlines() if s.startswith(marker + ' '))
            for copies in (0, 2):
                with self.subTest(marker=marker, copies=copies), self.assertRaisesRegex(ValueError, marker):
                    parse(log.replace(line, '\n'.join([line]*copies)), 'fulvene', 'gpu', cc3=True)
        for before, after in [('triples=gpu', 'triples=skipped'), ('triples=3360', 'triples=3375'),
                              ('CC3_ROUTE backend=gpu', 'CC3_ROUTE backend=cpu'),
                              ('arithmetic=fp64', 'arithmetic=fp32'), ('et=0 ', 'et=0.1 '),
                              ('feedback_s=0.3', 'feedback_s=0'), ('feedback_s=0.3', 'feedback_s=nan'),
                              ('cc3_s=0.4', 'cc3_s=0.2'), ('CC_RESULT ', 'CC_RESULT storage=tiled '),
                              ('backend=gpu', 'backend=hybrid'), ('fp64_steps=12', 'fp64_steps=11'),
                              ('CC_ITER step=6', 'CC_ITER step=7'),
                              ('EOM_CC3 backend=gpu', 'EOM_CC3 backend=cpu'),
                              ('actions=8', 'actions=2'), ('actions=8', 'actions=19'),
                              ('feedback_bytes=4096', 'feedback_bytes=0'),
                              ('EOM_RESULT verification=fp64', 'EOM_RESULT'),
                              ('4096 verification=fp64', '4096 verification=fast'),
                              ('rechecks=0 verification=fp64', 'rechecks=0 verification=fp32')]:
            with self.subTest(before=before, after=after), self.assertRaises(ValueError):
                parse(log.replace(before, after), 'fulvene', 'gpu', cc3=True)

    def test_cc3_inner_history(self):
        log = cc3_log().replace('actions=8', 'actions=7')
        log += ''.join(f'EOM_ITER step={i} complex=0 full={int(i in (3, 6, 8))} deferred={int(i == 6)}\n'
                       for i in range(1, 9))
        log += 'EOM_CC3_INNER refreshes=3 model_steps=5 secants=2 olsen=12 unscaled=1 skipped=1\n'
        work = parse(log, 'fulvene', 'gpu', cc3=True)['actual']['eom']
        self.assertEqual((work['actions'], work['refreshes'], work['model_steps'], work['skipped']),
                         (7, 3, 5, 1))
        for old, new in [('refreshes=3', 'refreshes=4'), ('secants=2', 'secants=3'),
                         ('skipped=1', 'skipped=0'), ('model_steps=5', 'model_steps=4'),
                         ('olsen=12', 'olsen=15'), ('actions=7', 'actions=8'),
                         ('complex=0 full=1', 'complex=1 full=1'), ('deferred=1', 'deferred=0')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                parse(log.replace(old, new), 'fulvene', 'gpu', cc3=True)

    def test_cc3_search(self):
        log = cc3_log().replace('fp32_steps=0 fp64_steps=12 reused_steps=0 rechecks=0',
                                'fp32_steps=8 fp64_steps=2 reused_steps=2 rechecks=1')
        with self.assertRaisesRegex(ValueError, 'CC3 search'):
            parse(log, 'fulvene', 'gpu', cc3=True)
        log = log.replace('triples=gpu precision=fp64', 'triples=gpu precision=fast')
        log += 'CC_PRECISION stage=eom moduli=14 int8_calls=0\n'
        run = parse(log, 'fulvene', 'gpu', cc3=True, gpu_precision='fast')
        self.assertEqual(run['coverage'], 'matched')
        self.assertEqual(run['actual']['cc3']['reused_steps'], 2)
        self.assertEqual(run['actual']['cc3']['fp32_steps'], 8)
        self.assertEqual(run['actual']['eom']['precision'], 'fp64')
        tensor = (log.replace('arithmetic=fp64', 'arithmetic=int8_split')
                  .replace('fp64_steps=2', 'fp64_steps=1 tensor_steps=1'))
        with self.assertRaisesRegex(ValueError, 'CC3_TENSOR'):
            parse(tensor, 'fulvene', 'gpu', cc3=True, gpu_precision='fast')
        tensor += 'CC3_TENSOR selected=1\n'
        data = parse(tensor, 'fulvene', 'gpu', cc3=True, gpu_precision='fast')
        self.assertEqual(data['actual']['cc3']['tensor_steps'], 1)
        response = (tensor.replace('EOM_CUDA ', 'EOM_CUDA tensor_actions=5 ')
                    .replace('precision=fp64 nroots', 'precision=fast nroots'))
        response += 'EOM_CC3_TENSOR selected=1\n'
        data = parse(response, 'fulvene', 'gpu', cc3=True, gpu_precision='fast')
        self.assertEqual(data['actual']['eom']['tensor_actions'], 5)
        coarse = response.replace('tensor_actions=5', 'ground_cache_bytes=4000 fp32_actions=5')
        coarse += 'EOM_CC3_FP32 selected=1\n'
        work = parse(coarse, 'fulvene', 'gpu', cc3=True, gpu_precision='fast')['actual']['eom']
        self.assertEqual((work['fp32_actions'], work['ground_cache_bytes']), (5, 4000))
        for key, value in [('FP32 selected=1', 'FP32 selected=0'), ('fp32_actions=5', 'fp32_actions=-1'),
                           ('fp32_actions=5', 'fp32_actions=5 tensor_actions=1'),
                           ('ground_cache_bytes=4000', 'ground_cache_bytes=13000')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                parse(coarse.replace(key, value), 'fulvene', 'gpu', cc3=True, gpu_precision='fast')
        for key, value in [('selected=1', 'selected=0'), ('tensor_actions=5', 'tensor_actions=6'),
                           ('tensor_actions=5', 'tensor_actions=-1')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                parse(response.replace(key, value), 'fulvene', 'gpu', cc3=True, gpu_precision='fast')
        retry = tensor.replace('fp64_steps=1 tensor_steps=1', 'fp64_steps=2 tensor_steps=0')
        with self.assertRaisesRegex(ValueError, 'CC3 search'):
            parse(retry, 'fulvene', 'gpu', cc3=True, gpu_precision='fast')
        retry += 'CC3_TENSOR_RETRY reason=nonfinite\n'
        data = parse(retry, 'fulvene', 'gpu', cc3=True, gpu_precision='fast')
        self.assertEqual(data['actual']['cc3']['tensor_retries'], 1)
        for before, after in [('fp64_steps=1', 'fp64_steps=0'), ('tensor_steps=1', 'tensor_steps=2'),
                              ('arithmetic=int8_split', 'arithmetic=fp64')]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                parse(tensor.replace(before, after), 'fulvene', 'gpu', cc3=True, gpu_precision='fast')
        for before, after in [('reused_steps=2', 'reused_steps=1'), ('rechecks=1', 'rechecks=2'),
                              ('fp32_steps=8 fp64_steps=2', 'fp32_steps=9 fp64_steps=1'),
                              ('fp32_steps=8 fp64_steps=2', 'fp32_steps=1 fp64_steps=9'),
                              ('int8_calls=0', 'int8_calls=4')]:
            with self.subTest(before=before, after=after), self.assertRaises(ValueError):
                parse(log.replace(before, after), 'fulvene', 'gpu', cc3=True, gpu_precision='fast')

    def test_cc3_single_and_multi_cli(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            ref = Path(directory) / 'multi'
            target = Path(directory) / 'single'
            args = ['--cc3', '--cases', 'fulvene']
            for folder, single in [(ref, False), (target, True)]:
                self.assertEqual(main(['prepare', '--out', str(folder)] + args + (['--single'] if single else [])), 0)
                for mode in ('cpu', 'gpu'):
                    path = folder / 'fulvene' / mode
                    self.assertEqual(json.loads((path / 'input.json').read_text()),
                                     deck('fulvene', mode, cc3=True, single=single))
                    (path / 'exitcode').write_text('0')
                    (path / 'output.log').write_text(cc3_log(mode, single))
                    (path / 'time.txt').write_text('wall_s=2 rss_kib=1024\n')
            cmd = ['compare', '--single', '--out', str(target), '--multiroot', str(ref), '--different-hosts']
            self.assertEqual(main(cmd + args), 0)
            result = json.loads((target / 'report.json').read_text())['fulvene']
            self.assertTrue(result['passed'])
            self.assertFalse(result['accepted'])
            self.assertEqual(result['first_root_check']['gpu']['status'], 'matched')
            self.assertNotIn('wall_ratio', result)
            self.assertFalse(compare(target / 'fulvene', 'fulvene', single=True)['passed'])
            for base, single in [(target, True), (ref, False)]:
                path = base / 'fulvene/gpu'
                mixed = deck('fulvene', 'gpu', single=single, cc3=True, gpu_precision='fast')
                (path / 'input.json').write_text(json.dumps(mixed))
                log = cc3_log(single=single).replace('triples=gpu precision=fp64', 'triples=gpu precision=fast')
                (path / 'output.log').write_text(log + '\nCC_PRECISION stage=eom moduli=14 int8_calls=0\n')
                result = compare(target / 'fulvene', 'fulvene', single=True, multiroot=ref, cc3=True, gpu_precision='fast')
                self.assertTrue(result['passed'])
            (ref / 'fulvene/gpu/output.log').write_text(LOG)
            self.assertFalse(compare(target / 'fulvene', 'fulvene', single=True, multiroot=ref,
                                     cc3=True, gpu_precision='fast')['passed'])


class Benchmark(unittest.TestCase):
    def test_dense_limits(self):
        self.assertEqual(dimensions('watertz')['vector'], 22790)
        self.assertEqual([name for name in DEFAULT if dimensions(name)['oversized']],
                         ['tpe', 'naphthalene', 'rpsb6'])
        for name in DEFAULT:
            plan = dimensions(name, single=True)
            self.assertEqual(plan['nroots'], 1)
            self.assertEqual(plan['vector_bytes'], 8*plan['vector'])
            strip = plan['ovvv_strip_occ']
            self.assertLess(strip*plan['v']**3, 2**31)
            self.assertGreaterEqual(plan['ovvv_min_strips']*strip, plan['o'])
            if 'ovvv' in plan['oversized']:
                self.assertGreaterEqual((strip+1)*plan['v']**3, 2**31)

    def test_single_inputs(self):
        with TemporaryDirectory() as directory:
            self.assertEqual(main(['prepare', '--out', directory, '--single']), 0)
            for name in DEFAULT:
                for mode in ('cpu', 'gpu'):
                    spec = deck(name, mode)
                    spec['bagel'][2]['nroots'] = 1
                    path = Path(directory) / name / mode / 'input.json'
                    self.assertEqual(json.loads(path.read_text()), spec)
        with self.assertRaises(ValueError):
            parse(LOG, 'fulvene', 'gpu', single=True)

    def test_single_first_root(self):
        with TemporaryDirectory() as directory:
            reference = Path(directory) / 'reference'
            target = Path(directory) / 'single'
            main(['prepare', '--out', str(reference), '--cases', 'fulvene'])
            main(['prepare', '--out', str(target), '--cases', 'fulvene', '--single'])
            target = target / 'fulvene'
            first = '\n'.join(line for line in LOG.splitlines() if 'root=2 ' not in line)
            first = first.replace('nroots=2', 'nroots=1')
            second = first.replace('omega=0.1', 'omega=0.2').replace('-100.4', '-100.3')
            for mode in ('cpu', 'gpu'):
                for folder, log in [(target, first), (reference / 'fulvene', LOG)]:
                    (folder / mode / 'exitcode').write_text('0')
                    (folder / mode / 'output.log').write_text(log.replace('gpu', mode))
            self.assertTrue(compare(target, 'fulvene', single=True, multiroot=reference)['passed'])
            for mode in ('cpu', 'gpu'):
                (target / mode / 'output.log').write_text(second.replace('gpu', mode))
            self.assertTrue(compare(target, 'fulvene', single=True)['passed'])
            result = compare(target, 'fulvene', single=True, multiroot=reference)
            self.assertFalse(result['passed'])
            for check in result['first_root_check'].values():
                self.assertEqual(check['status'], 'higher_root')
                self.assertEqual(check['nearest_root'], 2)
            (reference / 'fulvene/gpu/exitcode').write_text('1')
            result = compare(target, 'fulvene', single=True, multiroot=reference)
            self.assertEqual(result['first_root_check']['gpu']['status'], 'invalid_reference')

    def test_same_reference(self):
        with TemporaryDirectory() as directory:
            self.assertEqual(main(['prepare', '--out', directory]), 0)
            self.assertEqual(len(list(Path(directory).glob('*/*/input.json'))), 16)
        for name in DEFAULT:
            mol, hf, _, cas = base(name)['bagel']
            mol.pop('gpu', None)
            cpu = deck(name, 'cpu')['bagel']
            gpu = deck(name, 'gpu')['bagel']
            self.assertEqual(cpu[:2], [mol, hf])
            self.assertFalse(cpu[2].pop('gpu'))
            self.assertTrue(gpu[2].pop('gpu'))
            self.assertEqual(cpu, gpu)
            self.assertEqual(cpu[2]['ncore'], CASES[name]['frozen'])
            self.assertEqual(cpu[2]['nroots'], cas['nstate'] - 1)

    def test_coverage_and_residuals(self):
        self.assertEqual(parse(LOG, 'fulvene', 'cpu')['coverage'], 'mismatch')
        self.assertTrue(parse(LOG, 'fulvene', 'gpu')['convergence'])
        for before, after in [('5e-9', '2e-8'), ('norm=2e-9', 'norm=2e-7'), ('4e-12', '4e-10')]:
            self.assertFalse(parse(LOG.replace(before, after), 'fulvene', 'gpu')['convergence'])
        for before, after in [('root=2', 'root=1'), ('5e-9', 'nan'), ('nroots=2', 'nroots=3'),
                              ('omega=0.2', 'omega=0.3'), ('frozen=6', 'frozen=0'),
                              ('d2h=25', 'd2h=0'), ('EOM_RESULT', 'EXCEPTION RAISED: solver failed')]:
            with self.assertRaises(ValueError):
                parse(LOG.replace(before, after), 'fulvene', 'gpu')

    def test_search_precision(self):
        self.assertEqual(deck('fulvene', 'cpu', gpu_precision='fast'), deck('fulvene', 'cpu'))
        log = LOG.replace('precision=fp64', 'precision=fast').replace('nroots=2', 'verification=fp64 nroots=2')
        log += '\nCC_PRECISION stage=eom moduli=14 int8_calls=2\n'
        trial = parse(log, 'fulvene', 'gpu', gpu_precision='fast')
        self.assertEqual(trial['coverage'], 'matched')
        self.assertEqual(trial['actual']['eom']['int8_calls'], 2)
        self.assertEqual(parse(log, 'fulvene', 'gpu')['coverage'], 'mismatch')
        for before, after in [('moduli=14', 'moduli=18'), ('int8_calls=2', 'int8_calls=0'),
                              ('verification=fp64', ''), ('verification=fp64', 'verification=fast')]:
            with self.assertRaises(ValueError):
                parse(log.replace(before, after), 'fulvene', 'gpu', gpu_precision='fast')
        native = log.replace('int8_calls=2', 'int8_calls=0')
        native = native.replace('precision=fast verification', 'precision=fp64 verification')
        r = parse(native, 'fulvene', 'gpu', gpu_precision='fast')
        self.assertEqual(r['coverage'], 'matched')
        self.assertEqual(r['actual']['eom']['precision'], 'fp64')

    def test_davidson_storage(self):
        self.assertIsNone(parse(LOG, 'fulvene', 'gpu')['actual']['eom']['verification'])
        log = LOG.replace('EOM_RESULT ', 'EOM_RESULT vectors=host verification=fp64 ')
        log += '\nEOM_PLAN host_vector_bytes=4096\n'
        self.assertEqual(parse(log, 'fulvene', 'gpu')['coverage'], 'matched_host_vectors')
        with self.assertRaisesRegex(ValueError, 'FP64 verification'):
            parse(log.replace('verification=fp64', ''), 'fulvene', 'gpu')
        with self.assertRaisesRegex(ValueError, 'host Davidson'):
            parse(log.replace('4096', '0'), 'fulvene', 'gpu')

    def test_hybrid_stage_evidence(self):
        sample = '\n'.join(line for line in LOG.splitlines()
                           if not line.startswith(('EOM_CUDA', 'EOM_ROOT root=2')))
        sample = (sample.replace('nroots=2', 'nroots=1').replace('o=15 v=93', 'o=24 v=610')
                  .replace('q=558 frozen=6', 'q=1408 frozen=10'))
        sample += '\nCC_WIDE_PLAN mapped_bytes=0\nEOM_WIDE_PLAN mapped_bytes=0\n'
        sample += 'CC_WIDE_DIIS history=7 ram_vectors=14 disk_vectors=0 disk_bytes=0\n'
        routes = """
CC_WIDE_ROUTE stage=transform gpu_tiles=6 cpu_products=0 gpu_flops=100
CC_WIDE_ROUTE stage=ccsd gpu_tiles=100 cpu_products=0 gpu_flops=5e12
CC_WIDE_ROUTE stage=eom gpu_tiles=200 cpu_products=2 gpu_flops=1e13
"""
        hybrid = sample.replace('backend=gpu', 'backend=hybrid') + routes
        name = 'naphthalene'
        mixed = (hybrid.replace('precision=fp64', 'precision=fast')
                 .replace('nroots=1', 'verification=fp64 nroots=1'))
        mixed += ('\nCC_WIDE_PRECISION moduli=14 int8_calls=7\n'
                  'CC_WIDE_PRECISION moduli=14 int8_calls=4 stage=eom\n')
        data = parse(mixed, name, 'gpu', single=True, gpu_precision='fast')
        self.assertEqual(data['actual']['eom']['int8_calls'], 4)
        self.assertEqual(data['actual']['ccsd']['int8_calls'], 7)
        for a, b in [('disk_vectors=0', 'disk_vectors=1'), ('disk_bytes=0', 'disk_bytes=64'),
                     ('history=7', 'history=6'), ('ram_vectors=14', 'ram_vectors=12'),
                     ('mapped_bytes=0', 'mapped_bytes=0 t_disk=1'),
                     ('CC_WIDE_PRECISION', 'CC_PRECISION'), ('int8_calls=4', 'int8_calls=0'),
                     ('verification=fp64', 'verification=fast'), ('moduli=14', 'moduli=18')]:
            with self.assertRaises(ValueError):
                parse(mixed.replace(a, b), name, 'gpu', single=True, gpu_precision='fast')
        with TemporaryDirectory() as directory:
            main(['prepare', '--single', '--out', directory, '--cases', name])
            folder = Path(directory) / name
            for mode, text in [('cpu', sample.replace('gpu', 'cpu')), ('gpu', hybrid)]:
                (folder / mode / 'exitcode').write_text('0')
                (folder / mode / 'output.log').write_text(text)
            report = compare(folder, name, single=True)
            self.assertTrue(report['passed'])
            gpu = report['runs']['gpu']
            self.assertEqual(gpu['coverage'], 'matched_hybrid')
            self.assertEqual(gpu['actual']['ccsd']['cpu_products'], 0)
            self.assertEqual(gpu['actual']['eom']['gpu_tiles'], 200)
        for before, after in [('stage=eom', 'stage=other'), ('stage=ccsd', 'stage=eom'),
                              ('gpu_tiles=100', 'gpu_tiles=0'), ('gpu_tiles=200', 'gpu_tiles=0'),
                              ('gpu_flops=5e12', 'gpu_flops=0'), ('gpu_flops=1e13', 'gpu_flops=nan'),
                              ('cpu_products=2', 'cpu_products=-1')]:
            with self.assertRaises(ValueError):
                parse(hybrid.replace(before, after), name, 'gpu', single=True)
        partial = hybrid.replace('EOM_RESULT backend=hybrid', 'EOM_RESULT backend=cpu')
        self.assertEqual(parse(partial, name, 'gpu', single=True)['coverage'], 'mismatch')
        for marker in ('CC_WIDE_PLAN', 'EOM_WIDE_PLAN', 'CC_WIDE_DIIS'):
            line = next(s for s in hybrid.splitlines() if s.startswith(marker + ' '))
            for copies in (0, 2):
                with self.assertRaisesRegex(ValueError, marker):
                    parse(hybrid.replace(line, '\n'.join([line] * copies)), name, 'gpu', single=True)
        for marker in ('CC_WIDE_PLAN', 'EOM_WIDE_PLAN'):
            for mode, log in [('gpu', hybrid), ('cpu', sample.replace('gpu', 'cpu'))]:
                mapped = log.replace(f'{marker} mapped_bytes=0', f'{marker} mapped_bytes=4096')
                with self.assertRaisesRegex(ValueError, 'mapped_bytes'):
                    parse(mapped, name, mode, single=True)

    def test_gap_and_process_status(self):
        with TemporaryDirectory() as directory:
            main(['prepare', '--out', directory, '--cases', 'fulvene'])
            folder = Path(directory) / 'fulvene'
            for mode in ('cpu', 'gpu'):
                (folder / mode / 'exitcode').write_text('0')
                (folder / mode / 'output.log').write_text(LOG.replace('gpu', mode))
            self.assertTrue(compare(folder, 'fulvene')['passed'])
            for mode, time in [('cpu', 10), ('gpu', 5)]:
                (folder / mode / 'time.txt').write_text(f'wall_s={time} rss_kib=1024\n')
            self.assertEqual(compare(folder, 'fulvene')['wall_ratio'], 2)
            cross_host = compare(folder, 'fulvene', different_hosts=True)
            self.assertTrue(cross_host['passed'])
            self.assertNotIn('wall_ratio', cross_host)
            self.assertEqual(cross_host['runs']['gpu']['timing']['wall_s'], 5)
            # Two sub-threshold energy errors can still violate the pairwise gap target.
            shifted = LOG.replace('-100.4', '-100.4000000008').replace('omega=0.1', 'omega=0.0999999992')
            shifted = shifted.replace('-100.3', '-100.2999999992').replace('omega=0.2', 'omega=0.2000000008')
            (folder / 'gpu/output.log').write_text(shifted)
            report = compare(folder, 'fulvene')
            self.assertFalse(report['passed'])
            self.assertEqual(report['accuracy']['E2-E1']['accuracy'], 'over_target')
            (folder / 'gpu/exitcode').write_text('9')
            self.assertFalse(compare(folder, 'fulvene')['accuracy'])


class GapComparison(unittest.TestCase):
    job = dict(case='fulvene', backend='gpu', sample=1)
    audited = dict(execution='completed', convergence='converged', path='gpu/fulvene-1',
                   solver_errors=[], settings_match=True, code=0,
                   energies={'xms': [-100.5, -100.375, -100.25]})

    def test_xms_spectrum_and_audit(self):
        with patch.object(eom_gap, 'sample') as read_sample:
            def audited(**changes):
                read_sample.return_value = dict(self.audited, **changes)
                return eom_gap.xms_run(Path('.'), dict(precision='fast'), self.job)

            self.assertEqual(audited()['gap'], 0.125)
            for change in [dict(execution='failed'), dict(convergence='failed'), dict(code=1),
                           dict(solver_errors=['unexpected backend']), dict(settings_match=False)]:
                self.assertNotIn('gap', audited(**change))
            for invalid in [[1, 2], [1, 3, 2], [1, 2, float('nan')]]:
                with self.assertRaises(ValueError):
                    audited(energies={'xms': invalid})

    def test_eom_audit(self):
        run = dict(execution='completed', convergence=True, coverage='matched_hybrid', ground=-100.5,
                   roots=[dict(omega=0.15, total=-100.35, residual=1e-10)])
        xms = dict(gap=0.125)
        result = eom_gap.compare_gap(run, xms)
        self.assertAlmostEqual(result['eom_minus_xms_eV'], 0.025 * eom_gap.EV)
        self.assertFalse(result['accepted'])
        for change in [dict(coverage='mismatch'), dict(convergence=False), dict(execution='unknown'),
                       dict(error='Nonzero mapped_bytes')]:
            self.assertNotIn('eom_minus_xms_eV', eom_gap.compare_gap(dict(run, **change), xms))

    def test_gap_command(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            root = Path(directory)
            main(['prepare', '--single', '--cases', 'fulvene', '--out', directory])
            folder = root / 'fulvene/gpu'
            first = '\n'.join(line for line in LOG.splitlines() if 'root=2 ' not in line)
            (folder / 'output.log').write_text(first.replace('nroots=2', 'nroots=1'))
            (folder / 'exitcode').write_text('0')
            plan = dict(method='xms-caspt2', tasks=['energy'], precision='fast', jobs=[self.job])
            (root / 'plan.json').write_text(json.dumps(plan))
            args = ['--cases', 'fulvene', '--xms', directory, '--eom', directory]
            report = root / 'report.json'
            with patch.object(eom_gap, 'sample', return_value=self.audited):
                self.assertEqual(eom_gap.main(args + ['--report', str(report)]), 0)
                row = json.loads(report.read_text())['cases']['fulvene']
                self.assertAlmostEqual(row['eom_eV'], 0.1 * eom_gap.EV)
                self.assertAlmostEqual(row['xms_eV'], 0.125 * eom_gap.EV)
                self.assertAlmostEqual(row['eom_minus_xms_eV'], -0.025 * eom_gap.EV)
                missing = root / 'missing.json'
                self.assertEqual(eom_gap.main(args + ['--sample', '2', '--report', str(missing)]), 1)
                self.assertNotIn('eom_minus_xms_eV', json.loads(missing.read_text())['cases']['fulvene'])
                cc3 = deck('fulvene', 'gpu', single=True, cc3=True, gpu_precision='fast')
                (folder / 'input.json').write_text(json.dumps(cc3))
                text = cc3_log(single=True).replace('triples=gpu precision=fp64', 'triples=gpu precision=fast')
                (folder / 'output.log').write_text(text + '\nCC_PRECISION stage=eom moduli=14 int8_calls=0\n')
                self.assertEqual(eom_gap.main(args + ['--report', str(root / 'wrong.json')]), 1)
                path = root / 'cc3.json'
                self.assertEqual(eom_gap.main(args + ['--cc3', '--gpu-precision', 'fast', '--report', str(path)]), 0)
                data = json.loads(path.read_text())
                self.assertEqual(data['eom_method'], 'eom-cc3')
                self.assertAlmostEqual(data['cases']['fulvene']['eom_minus_xms_eV'], -0.025 * eom_gap.EV)
                plan['jobs'].append(self.job)
                (root / 'plan.json').write_text(json.dumps(plan))
                with self.assertRaises(SystemExit):
                    eom_gap.main(args + ['--report', str(root / 'duplicate.json')])
