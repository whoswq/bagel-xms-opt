"""Li3 doublet SA2-CAS(3,12) standard jobs and analytic response audit."""
from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools.gpu.bench.__main__ import main
from tools.gpu.bench.cases import base, CASES, DEFAULT, INPUTS, SUITE, TASKS, select
from tools.gpu.bench.prepare import job, PRECISIONS
from tools.gpu.bench.report import audit
from tools.gpu.bench.tests import test_li3


class DoubletBenchmark(TestCase):
    def test_energy_decks(self):
        for method in ('rohf', 'casscf', 'xms-caspt2'):
            self.assertEqual(select(['li3_sa2'], method, ['energy'], 'both'),
                             [('li3_sa2', 'cpu'), ('li3_sa2', 'gpu')])
            for mode in PRECISIONS:
                cpu, gpu = [job('li3_sa2', method, ['energy'], k, precision=mode)['bagel'] for k in ('cpu', 'gpu')]
                self.assertEqual(gpu[0].pop('gpu')['precision'], mode)
                self.assertEqual(cpu[:4], gpu[:4])
                self.assertNotIn('compensated_df', cpu[1])
                self.assertEqual((cpu[1]['title'], cpu[1]['nopen']), ('rohf', 1))
                if method == 'rohf':
                    self.assertEqual(len(cpu), 2)
                if method == 'xms-caspt2':
                    self.assertEqual(gpu[-1]['csf_table'], cpu[3]['csf_table'])
                    self.assertTrue(gpu[-1]['smith_opt']['reuse_df'])
                    self.assertTrue(cpu[-1]['frozen'])
        for method in ('rhf', 'mrci', 'sc-nevpt2'):
            with self.assertRaises(ValueError):
                job('li3_sa2', method, ['energy'], 'cpu')
        with self.assertRaises(ValueError):
            job('fulvene', 'rohf', ['energy'], 'gpu')
        for task in ('gradient', 'nac'):
            with self.assertRaises(ValueError):
                job('li3_sa2', 'rohf', ['energy', task], 'gpu')

    def test_table_header(self):
        with TemporaryDirectory() as tmp:
            table = Path(tmp) / base('li3_sa2')['bagel'][3]['csf_table']
            for na, nb in ((1, 1), (1, 2), (2, 2)):
                table.write_bytes(struct.pack('<8s3Q', b'BGCSF01\n', 12, na, nb))
                with self.assertRaisesRegex(ValueError, 'CSF table'):
                    job('li3_sa2', 'casscf', ['energy'], 'gpu', tables=tmp)

    def test_model_and_nested_methods(self):
        self.assertNotIn('li3_sa2', DEFAULT)
        self.assertEqual(CASES['li3_sa2']['csf'], 572)
        reference = json.loads((INPUTS / 'li3/input.json').read_text())['bagel']
        reference[2]['nact'] = 12
        reference[3].update(nstate=2, csf_table='cas3-12-doublet.bgcsf')
        self.assertEqual(base('li3_sa2')['bagel'], reference)
        for method in ('casscf', 'xms-caspt2'):
            for mode in PRECISIONS:
                for tasks in (['gradient'], ['nac'], TASKS):
                    cpu, gpu = [job('li3_sa2', method, tasks, k, precision=mode)['bagel']
                                for k in ('cpu', 'gpu')]
                    self.assertEqual(gpu[0].pop('gpu')['precision'], mode)
                    self.assertEqual(cpu[:3], gpu[:3])
                    self.assertEqual(cpu[1], reference[1])
                    for blocks in (cpu, gpu):
                        force = blocks[-1]
                        self.assertTrue(force['export'] and force['response_diagnostics'])
                        self.assertEqual(force['grads'], [SUITE['derivatives'][t] for t in tasks if t != 'energy'])
                        cas, = force['method']
                        self.assertEqual((cas['nspin'], cas['nstate'], cas['csf_table']),
                                         (1, 2, 'cas3-12-doublet.bgcsf'))
                        self.assertEqual(cas['zthresh'], 1.e-10)
                        self.assertEqual(cas['casscf_opt'].get('gpu', {}).get('response', False), blocks is gpu)
                        if method == 'xms-caspt2':
                            self.assertEqual(cas['title'], 'caspt2')
                            self.assertEqual(cas['smith'], SUITE['methods'][method]['smith'])
                            self.assertEqual(cas['smith_opt'].get('gpu_rdm', False), blocks is gpu)
                        else:
                            self.assertEqual(cas['title'], 'casscf')
                            self.assertNotIn('smith', cas)

    def test_workflows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'decks'
            main(['workflows', 'prepare', '--cases', 'li3_sa2', 'fulvene', '--root', str(root)])
            self.assertEqual(len(list(root.iterdir())), 24)
            self.assertEqual(len(list(root.glob('*/fulvene-gpu.json'))), 21)
            self.assertEqual(len(list(root.glob('*/li3_sa2-gpu.json'))), 21)
            self.assertFalse(list(root.glob('*-rhf-e/li3_sa2-gpu.json')))
            self.assertFalse(list(root.glob('*-rohf-e/fulvene-gpu.json')))
            for precision in PRECISIONS:
                self.assertTrue((root / f'{precision}-rohf-e/li3_sa2-gpu.json').is_file())
                self.assertTrue((root / f'{precision}-rhf-e/fulvene-gpu.json').is_file())

    @staticmethod
    def simulate(command, folder, env):
        blocks = json.loads((folder / 'input.json').read_text())['bagel']
        mode = blocks[0]['gpu']['precision'] if env['CUDA_VISIBLE_DEVICES'] else None
        text = 'using 1 threads per process\n* METHOD: MOLECULE      0.01\n* METHOD: ROHF      0.25\n'
        if mode:
            text += test_li3.OpenShell.profile(mode)
        else:
            text += test_li3.OpenShell.scf.replace('backend=cuda jk_calls=2', 'backend=cpu jk_calls=0')
        if len(blocks) > 2:
            text += DoubletBenchmark.correlated(folder, mode, blocks[-1])
        (folder / 'run.log').write_text(text)
        return dict(code=0, wall_s=1 if mode else 2, log_bytes=len(text))

    @staticmethod
    def correlated(folder, mode, final):
        xms = final['title'] == 'smith' or ('grads' in final and final['method'][0]['title'] == 'caspt2')
        guess = dict(rohf_energy=-22, nopen=1, nelec=3, nact=12, nclosed=3, threshold=.2,
                     active_occupied=2, active_virtual=10, external=123, orthogonality_error=0,
                     density_error=0, rotation_error=0, seconds=.01,
                     orbitals=[dict(mo=i+1, occupation=occ, energy=0, weight=0, source='inactive')
                               for i, occ in enumerate([2]*4 + [1] + [0]*133)])
        for i, source in enumerate(['avas', 'singly_occupied', 'avas'] + ['frontier_fill']*9, 3):
            guess['orbitals'][i]['source'] = source
        (folder / 'guess.json').write_text(json.dumps(guess))
        text = ''
        if mode:
            preconditioner = 'adaptive' if mode == 'fast' else 'fp64'
            text += f'CUDA_CAS_OPTIONS precision={mode} preconditioner={preconditioner}\n'
            text += 'CUDA_CASSCF FP64\nCUDA_CI rows=572 states=2 solves=1\n'
            if 'grads' in final:
                text += 'CAS_RESPONSE backend=cuda\nCAS_RESPONSE_STAGE name=z calls=2 failed=0\n'
            if xms:
                moduli = {'fast': 14, 'accurate': 18, 'fp64': 0}[mode]
                text += f'CASPT2_GPU_REQUEST moduli={20 if moduli else 0} iteration_moduli={moduli}\n'
                text += 'CASPT2_GPU_FOCK backend=cuda\nCASPT2_GPU_K2EXT backend=cuda\nCASPT2_GPU_RDM backend=cpu\n'
        text += """NATIVE_CSF_FCI_DONE roots=2 iterations=1 true_max_rms=1e-12 threshold=1e-10
Second-order optimization converged.
[CASOPT_PROF] macros=1 micros=0 total=0.200s
CAS_RESULT -22.1 -22.0
"""
        if xms:
            text += '  * freezing 3 orbitals\n'
            for i in range(2):
                if mode == 'fast':
                    text += (f'CASPT2_GPU_RESIDUAL state={i} steps=3 sectors=2 reason=none\n'
                             f'CASPT2_GPU_ITERATION state={i} requested=14 moduli=0 int8_calls=0 fp64_calls=2 '
                             'fp32_steps=2 correction_moduli=18 correction_int8=0 correction_fp64=1\n')
                steps = 3 if mode == 'fast' else 0
                text += f'CASPT2_STATE state={i} iters=3 residual=1e-12 converged=1 gpu_steps={steps}\n'
            text += ''.join(f'CASPT2_ENERGY_FULLPREC state={i} E={i-23}\n' for i in range(2))
        if 'grads' not in final:
            return text
        levels = [-23., -22.] if xms else [-22.1, -22.]
        (folder / 'ENERGY.out').write_text(''.join(f'{x:.10f}\n' for x in levels))
        for task in final['grads']:
            if xms:
                text += ''.join(f'CASPT2_LAMBDA_STATE state={i} iters=3 residual=1e-12 converged=1 gpu_steps=0\n'
                                for i in range(2))
            text += 'Z_NATIVE_RESIDUAL iterations=4 threshold=1e-10 orbital_rms=1e-12 scaled_ci_rms=0 converged=1\n'
            nac = task['title'] == 'nacme'
            sign = -1. if mode and nac else 1.
            text += 'CAS_DERIVATIVE ' + ('nacme 0 1 ' if nac else 'force 1 1 ') + f'{sign} 0 0 '*3 + '\n'
            text += f'CAS_SPECTRUM {levels[0]} {levels[1]}\n'
            path = folder / ('NACME_0_1.out' if nac else 'FORCE_1.out')
            path.write_text('0 1 2\n' + ''.join(f'{i} {sign:.10f} 0.0000000000 0.0000000000\n' for i in range(3)))
        return text

    def paired(self, root, method, tasks=('energy',), precision='fast'):
        args = ['run', '--cases', 'li3_sa2', '--method', method, '--tasks', *tasks,
                '--precision', precision, '--threads', '1', '--tables', str(root.parent),
                '--cpu-binary', '/bin/true', '--gpu-binary', '/bin/true',
                '--output', str(root), '--lock', str(root.parent/'lock')]
        with patch('tools.gpu.bench.run.launch', self.simulate), \
                patch('tools.gpu.bench.environment.capture', return_value=None), redirect_stdout(StringIO()):
            self.assertEqual(main(args), 0)
        return audit(root)

    def test_standalone_rohf(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            for precision in PRECISIONS:
                root = Path(tmp) / precision
                report = self.paired(root, 'rohf', precision=precision)
                self.assertEqual(report['cases']['li3_sa2']['speedup'], 2.)
                cpu, gpu = report['samples']
                self.assertEqual((cpu['accuracy'], gpu['accuracy']), ('reference', 'within_target'))
                for row, backend in ((cpu, 'cpu'), (gpu, 'cuda')):
                    self.assertEqual(row['coverage']['stages'], {'rohf': backend})
                    self.assertEqual(row['energies'], {'rohf': [-22]})
                    self.assertEqual(row['work']['scf']['s2'], .75)
                    self.assertEqual(row['timing'], 'comparable')
                    self.assertEqual(row['stages_s']['ROHF.wall_per_iteration'], [.25])
                    self.assertNotIn('table', json.loads((root / row['path'] / 'metadata.json').read_text()))
            root = Path(tmp) / 'fast'
            self.assertEqual(main(['audit', '--runs', str(root), '--gpu-reference', str(Path(tmp)/'accurate')]), 0)
            with (root / 'gpu-differences.csv').open() as stream:
                self.assertEqual([(r['stage'], r['item']) for r in csv.DictReader(stream)], [('rohf', 'E0')])
            self.reject_log_edits(root, [('converged=1', 'converged=0'), ('nalpha=5', 'nalpha=4'),
                                         ('scf=device', 'scf=absent'), ('rank=4', 'rank=3'),
                                         ('natural=device', 'natural=absent'), ('final_moduli=18', 'final_moduli=14')])

    def reject_log_edits(self, root, edits):
        file = root / 'gpu/li3_sa2-1/run.log'
        original = file.read_text()
        for old, new in edits:
            with self.subTest(old=old):
                self.assertIn(old, original)
                file.write_text(original.replace(old, new, 1))
                self.assertTrue(audit(root)['samples'][1]['solver_errors'])
        file.write_text(original)

    def test_xms_energy_audit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'results'
            table = Path(tmp) / 'cas3-12-doublet.bgcsf'
            table.write_bytes(struct.pack('<8s3Q', b'BGCSF01\n', 12, 2, 1))
            cpu, gpu = self.paired(root, 'xms-caspt2')['samples']
            self.assertEqual(cpu['coverage']['stages']['rohf'], 'cpu')
            self.assertEqual(gpu['coverage']['stages'], dict(rohf='cuda', ci='cuda', casscf='cuda',
                             fock='cuda', k2ext='cuda', rdm='cpu', amplitudes='cuda'))
            self.assertEqual(set(gpu['energies']), {'rohf', 'casscf', 'xms'})
            self.assertEqual(gpu['accuracy'], 'within_target')
            self.assertEqual(gpu['work']['correlated_closed'], 0)
            self.reject_log_edits(root, [('requested=14', 'requested=18'), ('sectors=2', 'sectors=7'),
                                         ('freezing 3', 'freezing 2')])
            path = root / gpu['path'] / 'guess.json'
            guess = json.loads(path.read_text())
            guess['orbitals'][4]['occupation'] = 2
            path.write_text(json.dumps(guess))
            self.assertIn('Invalid MO diagnostics', audit(root)['samples'][1]['solver_errors'])

    def test_workflow_audit(self):
        with TemporaryDirectory() as tmp, patch('tools.gpu.bench.run.launch', self.simulate), \
                patch('tools.gpu.bench.environment.capture', return_value=None):
            root = Path(tmp) / 'results'
            table = Path(tmp) / 'cas3-12-doublet.bgcsf'
            table.write_bytes(struct.pack('<8s3Q', b'BGCSF01\n', 12, 2, 1))
            args = ['--root', str(root), '--cases', 'li3_sa2', '--threads', '1', '--tables', tmp,
                    '--gpu-binary', '/bin/true', '--lock', str(Path(tmp)/'lock')]
            for action in ('run', 'audit'):
                with redirect_stderr(StringIO()), redirect_stdout(StringIO()) as output:
                    self.assertEqual(main(['workflows', action, *args]), 0)
                rows = json.loads(output.getvalue())['samples']
                self.assertEqual(len(rows), 21)
                by_job = {row['job']: row for row in rows}
                self.assertEqual(by_job['accurate-rohf-e']['exports'], 'log_only')
                for precision in ('fast', 'fp64'):
                    self.assertEqual(by_job[precision+'-rohf-e']['vs_accurate']['rohf']['accuracy'], 'within_target')
                    self.assertEqual(by_job[precision+'-xms-caspt2-egn']['exports'], 'complete')

    def test_run_and_audit(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            table = Path(tmp) / 'cas3-12-doublet.bgcsf'
            table.write_bytes(struct.pack('<8s3Q', b'BGCSF01\n', 12, 2, 1))
            for method in ('casscf', 'xms-caspt2'):
                for tasks in (['gradient'], ['nac'], TASKS):
                    root = Path(tmp) / (method + '-'.join(tasks))
                    cpu, gpu = self.paired(root, method, tasks)['samples']
                    self.assertEqual((cpu['exports'], gpu['exports']), ('complete', 'complete'))
                    self.assertEqual(gpu['coverage']['stages']['response'], 'cuda')
                    self.assertEqual(gpu['accuracy'], 'within_target')
                    self.assertEqual(set(gpu['vectors']), set(tasks) - {'energy'})
                    if method == 'xms-caspt2':
                        self.assertEqual(gpu['work']['lambda_rhs'], 2 * len(gpu['vectors']))
                    if 'nac' in tasks:
                        with (root / 'differences.csv').open() as stream:
                            self.assertEqual([r['phase'] for r in csv.DictReader(stream) if r['stage'] == 'nac'],
                                             ['-1']*3)
                    (root / gpu['path'] / 'ENERGY.out').write_text('0\n')
                    self.assertEqual(main(['audit', '--runs', str(root)]), 1)
                    sample = audit(root)['samples'][1]
                    self.assertEqual((sample['convergence'], sample['exports']), ('converged', 'failed'))
