from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools.gpu.bench.__main__ import main
from tools.gpu.bench.prepare import job
from tools.gpu.bench.report import parse, audit, summarize
from tools.gpu.bench.timings import observe

RHF = """RHF_RESULT energy=-1.3 residual=1e-13 iterations=5
* METHOD: MOLECULE      0.12
* METHOD: HF        0.25
"""
CAS = RHF + """
NATIVE_CSF_FCI_DONE roots=3 iterations=1 true_max_rms=1e-12 threshold=1e-10
Second-order optimization converged.
[CASOPT_PROF] macros=1 micros=0 total=0.200s
CAS_RESULT -1.1 -1 -.9
"""
XMS = CAS + ''.join(f"""CASPT2_STATE state={i} iters=3 residual=1e-12 converged=1 gpu_steps=0
CASPT2_ENERGY_FULLPREC state={i} E={i-3}
""" for i in range(3))


def check(method, log, tasks=('energy',)):
    spec = job('fulvene', method, tasks, 'cpu')
    result = dict(observe(log, tasks), driver='bagel')
    parse(log, result, spec, method)
    return result


class Report(TestCase):
    def test_ci_route(self):
        text = """CUDA_CAS_DEVICE sm=80 copy_GBs=501.25
CUDA_CI_ROUTE selected=streamed available=1024 batched=2048 streamed=900
GUGA_GRAPH rows=10 edges=61 bytes=345 coefficients=4 verified=1
CSF_MAP compact=0 original_bytes=312
CUDA_CI_ROUTE selected=host reason=incompatible_table
"""
        coverage = observe(text, ['energy'])['coverage']
        self.assertEqual([r['selected'] for r in coverage['CUDA_CI_ROUTE']], ['streamed', 'host'])
        self.assertEqual(coverage['CUDA_CAS_DEVICE'][0]['copy_GBs'], 501.25)
        self.assertEqual(coverage['GUGA_GRAPH'][0]['verified'], 1)
        self.assertEqual(coverage['CSF_MAP'][0]['compact'], 0)

    def test_parser(self):
        self.assertEqual(check('xms-caspt2', XMS)['energies']['xms'], [-3,-2,-1])
        for bad in (XMS.replace('E=-3','E=nan'), XMS.replace('converged=1','converged=0'),
                    XMS.replace('E=-2','E=inf'), XMS.replace('state=1','state=0'),
                    XMS.replace('Second-order optimization converged.', ''), XMS + 'EXCEPTION'):
            with self.assertRaises(ValueError):
                check('xms-caspt2', bad)
        nev = CAS + ('NEVPT2_RESULT backend=reference state=0 ref=-1.1 corr=-.1 total=-1.2 '
                     'sectors=-.1,0,0,0,0,0,0,0 seconds=2 rdm=.25 fock=.25 df=.25 active=.25 external=1 primed=0')
        result = check('sc-nevpt2', nev)
        self.assertEqual(result['energies']['sc-nevpt2'], [-1.2])
        self.assertEqual(result['stages_s']['NEVPT2.all_sectors'], [1])
        self.assertNotIn('NEVPT2.primed', result['stages_s'])
        with self.assertRaisesRegex(ValueError, 'perturbation sectors'):
            check('sc-nevpt2', nev.replace('sectors=-.1', 'sectors=1e999'))
        mrci = CAS + 'MRCI_PROFILE iterations=13 actions=15 action_s=.54\n'
        for i in range(3):
            mrci += (f'MRCI_STATE state={i} E={i-5} residual=1e-9 threshold=1e-6 converged=1\n'
                     f'MRCI_Q state={i} E={i-5.1}\nMRCI_QROT state={i} d2={i-5.2} d4={i-5.3}\n')
        self.assertEqual(check('mrci', mrci)['energies']['mrci+Qrot.d2'][0], -5.2)
        partial = check('mrci', mrci + '    * Qrot skipped for state   1 because the weight is small')
        self.assertNotIn('mrci+Qrot.d2', partial['energies'])
        self.assertEqual(partial['coverage']['mrci_qrot_skipped'], [1])

    def test_effective_thresholds(self):
        profile = ''.join(f'CASPT2_RESIDUAL_TARGET kind=T state={i} input=1e-10 effective=1e-11 schur=1\n'
                          for i in range(3))
        log = profile + XMS
        self.assertEqual(check('xms-caspt2', log)['energies']['xms'], [-3,-2,-1])
        with self.assertRaisesRegex(ValueError, 'amplitude residuals'):
            check('xms-caspt2', log.replace('residual=1e-12','residual=2e-11'))
        with self.assertRaisesRegex(ValueError, 'RHF convergence'):
            check('rhf', 'RHF_THRESH scf=1e-14 overlap=1e-8\n'+RHF)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            check('casscf', CAS+'CAS_RESULT -1.1 -1 -.9\n')

    def test_determinant_z_true_residuals(self):
        tasks = ['gradient', 'nac']
        text = CAS
        for steps, title in [(41, 'force 1 1'), (42, 'nacme 0 1')]:
            text += ('CAS_RESPONSE_Z threshold=1e-10 maxiter=400\n'
                     f'Z_STOP threshold=1e-10 orbital_rms=1e-11 scaled_ci_rms=6e-11 iterations={steps}\n'
                     'Z_TRUE_RESIDUAL threshold=1e-10 orbital_rms=1.1e-11 scaled_ci_rms=6.1e-11 '
                     f'iteration_sum={1.e-11+6.e-11!r} seconds=0.04\n'
                     f'CAS_DERIVATIVE {title} ' + '0 0 1 '*12 + '\nCAS_SPECTRUM -1.1 -1 -.9\n')
        result = check('casscf', text, tasks)
        self.assertEqual([s['iterations'] for s in result['work']['z']], [41, 42])
        self.assertEqual(result['work']['z'][0]['orbital_rms'], 1.1e-11)
        self.assertEqual(result['work']['z_stops'][0]['orbital_rms'], 1e-11)
        for key, change in [('Z_TRUE_RESIDUAL', 'missing'), ('Z_STOP', 'missing'),
                            ('6.1e-11', '9.5e-11'), ('6.1e-11', '-1e-11'),
                            ('iterations=41', 'iterations=401'), ('maxiter=400', 'maxiter=800'),
                            ('orbital_rms=1e-11', 'orbital_rms=1.2e-11'),
                            ('Z_STOP threshold=1e-10', 'Z_STOP threshold=1e-9')]:
            with self.subTest(key=key, change=change), self.assertRaises(ValueError):
                check('casscf', text.replace(key, change, 1), tasks)

    def test_single_and_joint(self):
        for method, log, roots in [('casscf', CAS, '-1.1 -1 -.9'), ('xms-caspt2', XMS, '-3 -2 -1')]:
            for tasks in (['gradient'], ['nac'], ['energy', 'gradient', 'nac']):
                text = log
                for kind, title in [('gradient', 'force 1 1'), ('nac', 'nacme 0 1')]:
                    if kind not in tasks:
                        continue
                    if method == 'xms-caspt2':
                        for i in range(3):
                            text += f'CASPT2_LAMBDA_STATE state={i} converged=1 residual=3e-13 iters=2\n'
                    text += ('Z_NATIVE_RESIDUAL threshold=1e-10 orbital_rms=2e-11 scaled_ci_rms=3e-12 '
                             'iterations=6 converged=1\n')
                    text += f'CAS_DERIVATIVE {title} ' + '0 0 1 '*12 + f'\nCAS_SPECTRUM {roots}\n'
                result = check(method, text, tasks)
                self.assertEqual(result['vectors'].keys(), set(tasks)-{'energy'})
                with self.assertRaises(ValueError):
                    check(method, text.replace('converged=1','converged=0'), tasks)
                if method == 'xms-caspt2' and len(tasks) == 3:
                    self.assertEqual(result['work']['lambda_iterations'], 12)
                    batch = ''.join(s for s in text.splitlines(True) if not s.startswith('CASPT2_LAMBDA_STATE'))
                    batch += ('CASPT2_GPU_LAMBDA state=1 target=0 steps=4 residual=4e-12 threshold=1e-11 accepted=1\n'
                              ' * CASPT2 lambda_batch solved K=2 targets (3 states, mode=auto, schur=1, teams=3x1, '
                              'op_calls=10, spectators=1, krylov_zero=1) in 1.500 s\n'
                              ' * CASPT2 lambda_batch cache hit for target=(1,1)\n'
                              ' * CASPT2 lambda_batch cache hit for target=(0,1)\n')
                    result = check(method, batch, tasks)
                    self.assertEqual(result['work']['lambda_batch_calls'], 10)
                    self.assertEqual(result['coverage']['gpu_lambda_steps'], 4)
                    self.assertEqual(result['coverage']['gpu_lambda_rhs'], 1)
                    self.assertEqual(result['coverage']['skipped_lambda_rhs'], 2)
                    self.assertEqual(result['coverage']['host_lambda_rhs'], 3)

    @patch('tools.gpu.bench.run.shutil.which', return_value=None)
    def test_dispatch_mismatch(self, _):
        with TemporaryDirectory() as tmp, patch('tools.gpu.bench.environment.capture', return_value=None), \
                redirect_stdout(StringIO()):
            root = Path(tmp)/'batch'
            binary = Path(tmp)/'BAGEL'
            binary.write_text('#!/bin/sh\necho "using 1 threads per process"\n'
                              'echo "CUDA DF-RHF device=0"\n'
                              'echo "CUDA_CAS_LEASE packed_reuse=1"\n'
                              'echo "CUDA_CI_PRECISION dav_trials=0 schur_trials=1"\n'
                              f'echo "{RHF}"\n')
            binary.chmod(0o700)
            args = ['run','--output',str(root),'--threads','1','--method','rhf','--cases','watertz',
                    '--backend','gpu','--gpu-binary',str(binary),'--lock',str(Path(tmp)/'lock'),
                    '--precision','fp64','--no-reuse-df']
            self.assertEqual(main(args), 1)
            summary = audit(root)
            sample = summary['samples'][0]
            self.assertEqual(sample['execution'], 'completed')
            self.assertEqual(sample['convergence'], 'converged')
            self.assertIn('Unexpected DF handoff', sample['solver_errors'])
            self.assertIn('Unexpected low-precision arithmetic', sample['solver_errors'])
            self.assertFalse(summary['cases']['watertz'])

    @patch('tools.gpu.bench.run.shutil.which', return_value=None)
    def test_independent_processes(self, _):
        with TemporaryDirectory() as tmp, patch('tools.gpu.bench.environment.capture', return_value=None), \
                redirect_stdout(StringIO()):
            root = Path(tmp)/'runs'/'batch'
            binary = Path(tmp)/'BAGEL'
            binary.write_text('#!/bin/sh\necho "using 1 threads per process"\n'
                              'if test -n "$CUDA_VISIBLE_DEVICES"; then\n'
                              'echo "CUDA DF-RHF device=0"\n'
                              f'echo "{RHF.replace("-1.3", "-1.300000005")}"\nelse\necho "{RHF}"\nfi\n')
            binary.chmod(0o700)
            args = ['run','--output',str(root),'--threads','1','--method','rhf','--cases','watertz','fulvene',
                    '--repeat','2','--cpu-binary',str(binary),'--gpu-binary',str(binary),'--lock',str(Path(tmp)/'lock')]
            self.assertEqual(main(args), 0)
            summary = json.loads((root/'summary.json').read_text())
            self.assertEqual(len(summary['samples']), 8)
            self.assertTrue(all(not r['accepted'] for r in summary['samples']))
            self.assertEqual(summary['samples'][1]['accuracy'], 'over_target')
            self.assertEqual(summary['cases']['fulvene']['gpu']['n'], 2)
            self.assertGreater(summary['cases']['watertz']['speedup'], 0)
            self.assertEqual(main(['report','--runs',str(root.parent)]), 0)
            (root/'gpu/watertz-1/run.log').write_text('truncated')
            self.assertEqual(main(['audit','--runs',str(root)]), 1)
            summary = audit(root)
            self.assertEqual(summary['cases']['watertz']['gpu']['n'], 1)
            self.assertEqual(len(summary['samples']), 8)
            p = root/'cpu/watertz-1/input.json'
            p.write_text(p.read_text().replace('1e-11','1e-5'))
            self.assertIn('Modified input', audit(root)['samples'][0]['solver_errors'])
            (root/'gpu/fulvene-1/exit.json').write_text('{"code": 0, "wall_s": 1e999}')
            self.assertEqual(audit(root)['cases']['fulvene']['gpu']['n'], 1)

    def test_caught_exception_with_exit_zero(self):
        with TemporaryDirectory() as tmp, patch('tools.gpu.bench.environment.capture', return_value=None), \
                redirect_stdout(StringIO()):
            root = Path(tmp)/'exception'
            binary = Path(tmp)/'BAGEL'
            binary.write_text('#!/bin/sh\necho "* METHOD: MOLECULE    0.12"\n'
                              'case "$PWD" in\n'
                              '  *-1) echo "  ERROR: EXCEPTION RAISED: startup failed" ;;\n'
                              '  *-2) echo "  ERROR ON MPI PROCESS 0: EXCEPTION RAISED: Max iteration reached" ;;\n'
                              'esac\nexit 0\n')
            binary.chmod(0o700)
            args = ['run','--output',str(root),'--threads','1','--method','rhf','--cases','watertz',
                    '--backend','cpu','--cpu-binary',str(binary),'--repeat','2']
            self.assertEqual(main(args), 1)
            result = audit(root)
            self.assertFalse(result['cases']['watertz'])
            self.assertEqual([s['convergence'] for s in result['samples']], ['unknown', 'failed'])
            for row in result['samples']:
                self.assertEqual(row['code'], 0)
                self.assertEqual(row['execution'], 'failed')
                self.assertIn('EXCEPTION RAISED', row['execution_error'])
                self.assertEqual(row['timing'], 'process_only')
                self.assertEqual(row['stages_s']['METHOD: MOLECULE'], [.12])

    def test_repeats(self):
        rows = [dict(case='watertz', backend='gpu', path=str(i), execution='completed', convergence='converged',
                     solver_errors=[], accuracy='unpaired', timing='comparable', stages_s={}, wall_s=w,
                     vectors={}, energies=dict(casscf=[-1+i*2.e-9,0.,1.]))
                for i,w in enumerate([5., 2., 3.])]
        group, diff = summarize(rows)
        self.assertNotIn('speedup', group['watertz'])
        self.assertEqual(group['watertz']['gpu']['median_wall_s'], 3.)
        self.assertEqual(len(diff), 14)

    def test_fixed_operators_do_not_pair_energies(self):
        for level in ('within_target', 'over_target', 'investigate'):
            row = dict(case='oxirane', backend='gpu', path='gpu/oxirane-1', execution='completed',
                       convergence='converged', solver_errors=[], timing='comparable', stages_s={},
                       wall_s=2., vectors={}, energies=dict(casscf=[-1., 0., 1.]),
                       operator_checks=[dict(item='active_eri', accuracy=level)])
            totals, diffs = summarize([row])
            self.assertEqual(row['accuracy'], 'unpaired')
            self.assertEqual(row['operator_accuracy'], level)
            self.assertEqual(diffs[0]['reference'], 'fixed_input')
            self.assertNotIn('speedup', totals['oxirane'])
