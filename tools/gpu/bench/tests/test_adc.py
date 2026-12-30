"""DF-ADC(2) input invariants, log evidence and the independent job runner."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools.gpu.bench import adc
from tools.gpu.bench.cases import DEFAULT, CASES, base


CPU = """RHF_THRESH scf=1e-11 overlap=1e-08
RHF_RESULT energy=-100 residual=4e-12 iterations=10
ADC_DIM o=15 v=93 q=558 frozen=6
ADC_ROOT root=1 omega=0.1 eV=2.72113860255 total=-100.4 residual=1e-11 singles=0.8
ADC_ROOT root=2 omega=0.2 eV=5.44227720509 total=-100.3 residual=1e-10 singles=0.9
ADC_RESULT backend=cpu precision=fp64 converged=1 nroots=2 mp2=-100.5 correlation=-0.5 matvecs=24 iterations=11 adc_s=0.4 transform_s=0.2
"""
GPU = """GPU_REQUEST device=0 precision=fp64
  CUDA DF-RHF device=0 n=114 aux=558
  CUDA_JK rank=21 seconds=0.001
  CUDA_SCF_PHASE iteration_moduli=0 orbital_moduli=0
  CUDA_SCF_PRECISION fast_evaluations=0 final_evaluations=10 final_moduli=0 orbital_moduli=0
ADC_CUDA bytes=60000
""" + CPU.replace('backend=cpu', 'backend=gpu')
FAST = """GPU_REQUEST device=0 precision=fast
  CUDA DF-RHF device=0 n=114 aux=558
  CUDA Ozaki II GEMMul8 3.5.7 moduli=0/20/20
  CUDA_JK rank=21 seconds=0.001
  CUDA_SCF_PHASE iteration_moduli=14 orbital_moduli=0
  CUDA_SCF_PHASE iteration_moduli=18 orbital_moduli=0
  CUDA_SCF_PRECISION fast_evaluations=8 final_evaluations=3 final_moduli=18 orbital_moduli=0
ADC_CUDA bytes=60000 fp32_products=14 exact_actions=6
""" + CPU.replace('backend=cpu precision=fp64', 'backend=gpu precision=fast verification=fp64')


class ADC(TestCase):
    def test_decks(self):
        with TemporaryDirectory() as tmp:
            self.assertEqual(adc.main(['prepare', '--out', tmp]), 0)
            for name in DEFAULT:
                mol, hf, _, cas = base(name)['bagel']
                for backend in ('gpu', 'cpu'):
                    path = Path(tmp)/name/backend/'input.json'
                    self.assertEqual(json.loads(path.read_text()), adc.deck(name, backend))
                    molecule, rhf, method = adc.deck(name, backend)['bagel']
                    self.assertEqual(rhf, hf)
                    self.assertEqual(method['ncore'], CASES[name]['frozen'])
                    self.assertEqual(method['nroots'], cas['nstate']-1)
                    self.assertEqual(method['gpu'], backend == 'gpu')
                    if backend == 'gpu':
                        self.assertEqual(molecule.pop('gpu'), dict(mol['gpu'], precision='fp64'))
                    self.assertEqual(molecule, {k: v for k, v in mol.items() if k != 'gpu'})
                    method['nroots'] = 1
                    self.assertEqual(method, adc.deck(name, backend, single=True)['bagel'][2])
        with self.assertRaises(ValueError):
            adc.deck('dz14', 'gpu')

    def test_integrity(self):
        self.assertTrue(adc.parse(CPU, 'fulvene', 'cpu')['convergence'])
        for old, new in (('iterations=11', 'iterations=81'), ('4e-12', '2e-11'),
                         ('1e-10', '3e-8'), ('converged=1', 'converged=0')):
            with self.subTest(old=old):
                self.assertFalse(adc.parse(CPU.replace(old, new), 'fulvene', 'cpu')['convergence'])
        for old, new in (('o=15', 'o=14'), ('frozen=6', 'frozen=5'), ('q=558', 'q=600'),
                         ('nroots=2', 'nroots=1'), ('root=2', 'root=1'), ('root=2', 'root=2 root=2'),
                         ('mp2=-100.5', 'mp2=-100'), ('total=-100.4', 'total=-100.3'),
                         ('singles=0.9', 'singles=1.1'), ('1e-10', 'nan'), ('2.72113860255', '0.1'),
                         ('adc_s=0.4', 'adc_s=-0.4'), ('matvecs=24', 'matvecs=1')):
            with self.subTest(old=old), self.assertRaises(ValueError):
                adc.parse(CPU.replace(old, new), 'fulvene', 'cpu')
        with self.assertRaises(ValueError):
            adc.parse(CPU, 'fulvene', 'cpu', single=True)

    def test_fast_decks(self):
        with TemporaryDirectory() as tmp:
            self.assertEqual(adc.main(['prepare', '--out', tmp, '--precision', 'fast']), 0)
            for name in DEFAULT:
                for mode in ('cpu', 'gpu'):
                    spec = adc.deck(name, mode)
                    if mode == 'gpu':
                        spec['bagel'][0]['gpu']['precision'] = 'fast'
                        spec['bagel'][2]['precision'] = 'fast'
                    self.assertEqual(json.loads((Path(tmp)/name/mode/'input.json').read_text()), spec)
        with self.assertRaises(ValueError):
            adc.deck('fulvene', 'gpu', precision='unknown')

    def test_fast_search(self):
        def coverage(log):
            return adc.parse(log, 'fulvene', 'gpu', precision='fast')['coverage']
        self.assertEqual(coverage(FAST), 'matched')
        reference = GPU.replace('GPU_REQUEST device=0 precision=fp64',
                                'GPU_REQUEST device=0 precision=fast\nCUDA_ADC_REFERENCE precision=fp64')
        reference = reference.replace('bytes=60000', 'bytes=60000 fp32_products=14 exact_actions=6').replace(
            'backend=gpu precision=fp64', 'backend=gpu precision=fast verification=fp64')
        self.assertEqual(coverage(reference), 'matched')
        self.assertEqual(coverage(reference.replace('REFERENCE precision=fp64', 'REFERENCE precision=fast')), 'mismatch')
        self.assertEqual(coverage('CUDA_ADC_REFERENCE precision=fp64\n' + FAST), 'mismatch')
        native = FAST.replace('fp32_products=14', 'fp32_products=0').replace(
            'precision=fast verification', 'precision=fp64 verification')
        self.assertEqual(coverage(native), 'matched')
        self.assertEqual(adc.parse(CPU, 'fulvene', 'cpu', precision='fast')['coverage'], 'matched')
        for old, new in (('exact_actions=6', 'exact_actions=1'), ('exact_actions=6', 'exact_actions=25'),
                         ('exact_actions=6', ''), ('fp32_products=14', ''), ('fp32_products=14', 'fp32_products=-1'),
                         ('fp32_products=14', 'fp32_products=0'), ('verification=fp64', ''),
                         ('verification=fp64', 'verification=fast'), ('iteration_moduli=14', 'iteration_moduli=0'),
                         ('fast_evaluations=8', 'fast_evaluations=7'), ('final_moduli=18', 'final_moduli=14'),
                         ('precision=fast verification', 'precision=fp64 verification')):
            with self.subTest(old=old, new=new):
                self.assertEqual(coverage(FAST.replace(old, new)), 'mismatch')
        current = GPU.replace('bytes=60000', 'bytes=60000 fp32_products=0 exact_actions=24').replace(
            'converged=1', 'converged=1 verification=fp64')
        self.assertEqual(adc.parse(current, 'fulvene', 'gpu')['coverage'], 'matched')
        mixed = current.replace('fp32_products=0', 'fp32_products=7')
        self.assertEqual(adc.parse(mixed, 'fulvene', 'gpu')['coverage'], 'mismatch')

    def test_backend_evidence(self):
        self.assertEqual(adc.parse(GPU, 'fulvene', 'gpu')['coverage'], 'matched')
        for old, new in (('backend=gpu', 'backend=cpu'), ('ADC_CUDA', 'SKIPPED'), ('bytes=60000', 'bytes=0'),
                         ('CUDA_JK', 'SKIPPED'), ('CUDA DF-RHF', 'SKIPPED'), ('GPU_REQUEST', 'SKIPPED'),
                         ('device=0', 'device=1'), ('final_evaluations=10', 'final_evaluations=5'),
                         ('precision=fp64', 'precision=fast'), ('final_moduli=0', 'final_moduli=14')):
            with self.subTest(old=old):
                row = adc.parse(GPU.replace(old, new), 'fulvene', 'gpu')
                self.assertTrue(row['convergence'])
                self.assertEqual(row['coverage'], 'mismatch')

    def test_device_handoff(self):
        log = GPU.replace('ADC_CUDA bytes=60000', 'CUDA_ADC_HANDOFF host_ao=0 device=1\n'
                          'ADC_PLAN backend=gpu tile=3 bytes=50000 scratch=10000 reuse_df=1\n'
                          'ADC_CUDA bytes=60000 reuse_df=1')
        self.assertEqual(adc.parse(log, 'fulvene', 'gpu')['coverage'], 'matched')
        for old, new in [('host_ao=0', 'host_ao=2'), ('CUDA_ADC_HANDOFF', 'OTHER'),
                         ('tile=3', 'tile=16'), ('bytes=50000', 'bytes=40000'),
                         ('scratch=10000 reuse_df=1', 'scratch=10000 reuse_df=0')]:
            with self.subTest(old=old):
                self.assertEqual(adc.parse(log.replace(old, new), 'fulvene', 'gpu')['coverage'], 'mismatch')

    def test_accuracy_separate_from_coverage(self):
        cpu = dict(adc.parse(CPU, 'fulvene', 'cpu'), execution='completed')
        trial = GPU.replace('omega=0.1 ', 'omega=0.100000002 ').replace('2.72113860255', '2.72113865698')
        gpu = dict(adc.parse(trial.replace('total=-100.4', 'total=-100.399999998'), 'fulvene', 'gpu'),
                   execution='completed')
        self.assertEqual(adc.compare(dict(gpu=gpu))['accuracy_status'], 'unpaired')
        row = adc.compare(dict(cpu=cpu, gpu=gpu))
        self.assertFalse(row['passed'])
        self.assertEqual(row['accuracy_status'], 'over_target')
        self.assertEqual(row['accuracy']['E2-E1']['accuracy'], 'over_target')
        self.assertNotIn('wall_ratio', row)

    def test_acceleration_evidence(self):
        log = FAST.replace('ADC_CUDA bytes=60000',
                           'ADC_ACCEL stage=mp2 moduli=20 probes=2 rejected=1 int8_calls=22 native_calls=1 '
                           'reuse=20 max_error=1e-10 scratch=6000\n'
                           'ADC_PLAN backend=gpu tile=3 bytes=50000 scratch=10000\n'
                           'ADC_CUDA bytes=60000 compressed=12 encoded_reuse=10 vv_cache=0 vv_hits=0 ozaki_peak=6000')
        def check(text):
            return adc.parse(text, 'fulvene', 'gpu', precision='fast')['coverage']
        self.assertEqual(check(log), 'matched')
        for old, new in [('stage=mp2', 'stage=verification'), ('moduli=20', 'moduli=14'),
                         ('rejected=1', 'rejected=2'), ('rejected=1', 'rejected=0'), ('reuse=20', 'reuse=23'),
                         ('ozaki_peak=6000', 'ozaki_peak=0'), ('vv_hits=0', 'vv_hits=7'),
                         ('encoded_reuse=10', 'encoded_reuse=14'), ('compressed=12', 'compressed=26')]:
            with self.subTest(old=old):
                self.assertEqual(check(log.replace(old, new)), 'mismatch')

    def test_block_evidence(self):
        log = FAST.replace('ADC_CUDA', 'ADC_PLAN backend=gpu tile=15 bytes=60000\n'
                           'ADC_CUDA block_pairs=5 t_pairs=5 df_pairs=5 dense_pairs=5 '
                           'compressed=12 encoded_reuse=10')
        def check(text):
            return adc.parse(text, 'fulvene', 'gpu', precision='fast')['coverage']
        self.assertEqual(check(log), 'matched')
        self.assertEqual(check(log.replace('dense_pairs=5', 'dense_pairs=0').replace('tile=15', 'tile=3')),
                         'matched')
        cached = log.replace('df_pairs=5', f'df_pairs=0 vv_cache={4*93**2*558}')
        self.assertEqual(check(cached), 'matched')
        self.assertEqual(check(cached.replace('dense_pairs=5', 'dense_pairs=0')), 'matched')
        for old, new in [('df_pairs=5', 'df_pairs=7'), ('tile=15', 'tile=3'),
                         ('t_pairs=5', 't_pairs=-1'), ('t_pairs=5', 't_pairs=4'), ('df_pairs=5', 'df_pairs=4'),
                         ('block_pairs=5', 'block_pairs=10'), ('tile=15', 'tile=15 spill_bytes=4096'),
                         ('dense_pairs=5', ''), ('compressed=12 encoded_reuse=10', 'compressed=8 encoded_reuse=8')]:
            with self.subTest(old=old):
                self.assertEqual(check(log.replace(old, new)), 'mismatch')

    def test_guard(self):
        with patch.object(Path, 'read_text', return_value='40000000 38000000 0 0 0 0 0'), \
                patch.object(adc.os, 'kill') as kill:
            adc.guard(99999999, adc.Event())
            kill.assert_called_once_with(99999999, adc.signal.SIGKILL)

    def test_run_and_reaudit(self):
        for mode, log in [('fp64', GPU), ('fast', FAST)]:
            with self.subTest(precision=mode):
                self.run_pair(mode, log)

    def run_pair(self, precision, gpu_log):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp)
            exe = out/'test_binary'
            exe.write_text("#!/bin/sh\ncase \"$CUDA_VISIBLE_DEVICES\" in\n"
                           "  1) cat <<'GPU'\n" + gpu_log + "GPU\n  ;;\n"
                           "  '') cat <<'CPU'\n" + CPU + "CPU\n  ;;\n  *) exit 3 ;;\nesac\n")
            exe.chmod(0o700)
            flags = ['--out', tmp, '--cases', 'fulvene', '--precision', precision]
            self.assertEqual(adc.main(['prepare', *flags]), 0)
            system = dict(affinity=sorted(os.sched_getaffinity(0)),
                          builds={str(exe): dict(files=adc.executable(exe))})
            with patch.object(adc, 'describe', return_value=system), \
                    patch('tools.gpu.bench.run.gpu_samples', return_value=nullcontext()):
                self.assertEqual(adc.main(['run', *flags, '--gpu-binary', str(exe), '--cpu-binary', str(exe),
                                           '--device', '1', '--threads', '1', '--lock', str(out/'lock')]), 0)
            self.assertTrue((out/'lock').is_file())
            self.assertEqual(adc.main(['compare', *flags]), 0)
            result = json.loads((out/'report.json').read_text())['fulvene']
            self.assertFalse(result['accepted'])
            self.assertGreater(result['wall_ratio'], 0)
            self.assertIn('E2-E1', result['accuracy'])
            self.assertEqual(result['runs']['gpu']['precision_requested'], precision)
            self.assertEqual(result['runs']['cpu']['precision_requested'], 'fp64')
            gpu = out/'fulvene/gpu'
            log = gpu/'run.log'
            log.write_text(log.read_text().replace('backend=gpu', 'backend=cpu'))
            report = out/'fallback.json'
            self.assertEqual(adc.main(['compare', *flags, '--report', str(report)]), 1)
            fallback = json.loads(report.read_text())['fulvene']
            self.assertNotIn('wall_ratio', fallback)
            self.assertEqual(fallback['accuracy']['omega1']['error'], 0)
            log.write_text(log.read_text()[:-3])
            self.assertIn('truncated', adc.read_run(gpu, 'fulvene', 'gpu')['error'])
