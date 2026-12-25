"""Reject false positives in the standalone open-shell comparison."""
import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tools.gpu.bench.precision import precision_errors
from tools.gpu.bench.timings import observe
from tools.gpu.check_li3 import check, main


class OpenShell(TestCase):
    pair = """CUDA_JK rank=5 coulomb=1
CUDA_JK rank=4 coulomb=0
"""
    guess = 'CUDA_JK rank=6 coulomb=1\n'
    export = ('CUDA_SCF_TRANSFERS iteration_h2d=0 iteration_d2h=24 diis_mapped_read_bytes=0 '
              'diis_mapped_write_bytes=0\nCUDA_OPEN_REFERENCE rank=5 natural=device rdm=device spin=device\n')
    scf = ('ROHF_RESULT energy=-22 residual=5e-12 iterations=1 nalpha=5 nbeta=4 '
           's2=0.75 backend=cuda jk_calls=2 converged=1\n')
    fast = ("""GPU_REQUEST device=0 precision=fast
CUDA_OPEN_HF method=rohf precision=fast scf=device jk=cuda
CUDA Ozaki II GEMMul8 test moduli=20/20/20
CUDA_RESIDENT_SCF n=138 orbital_moduli=0
""" + guess + 'CUDA_SCF_PHASE iteration_moduli=14 orbital_moduli=0\n' + pair +
            'CUDA_SCF_PHASE iteration_moduli=18 orbital_moduli=0\n' + pair +
            'CUDA_SCF_PRECISION fast_evaluations=1 final_evaluations=1 final_moduli=18 orbital_moduli=0 '
            'residual_moduli=0 residual_ozaki=0 residual_fp64=6 natural_moduli=0 natural_ozaki=0 '
            'natural_fp64=0 product_probes=0\n' +
            scf.replace('jk_calls=2', 'jk_calls=4') + export)
    verify = ("""GPU_REQUEST device=0 precision=fp64
CUDA_OPEN_HF method=rohf precision=fp64 scf=host jk=cuda
""" + guess + pair + scf +
              ''.join(f'GPU_CHECK {item} norm_error=1e-14 target=1e-11\n'
                      for item in 'S T V metric 3c J K F F_alpha F_beta'.split()))

    def run_log(self, text, precision='fast', verify=False, method='rohf'):
        def simulate(command, folder, env):
            mol, hf = json.loads((folder / 'input.json').read_text())['bagel']
            self.assertEqual((mol['basis'], mol['df_basis']), ('aug-cc-pvtz', 'tzvpp-jkfit'))
            self.assertEqual((hf['title'], hf['charge'], hf['nopen'], hf['df']), (method, 0, 1, True))
            self.assertEqual((hf['thresh'], hf['maxiter']), (1e-11, 100))
            self.assertEqual(mol['gpu']['precision'], precision)
            self.assertEqual(mol['gpu'].get('verify', False), verify)
            self.assertNotIn('resident_scf', mol['gpu'])
            (folder / 'run.log').write_text(text)
            return dict(code=0, wall_s=1)

        with TemporaryDirectory() as tmp, patch('tools.gpu.check_li3.launch', simulate):
            args = SimpleNamespace(method=method, device='0', lock=Path(tmp)/'lock', threads=1,
                                   precision=precision, verify=verify)
            return check(Path(tmp)/'gpu', 'BAGEL', args, True)

    @classmethod
    def profile(cls, mode):
        if mode == 'fast':
            return cls.fast
        moduli = {'accurate': 18, 'fp64': 0}[mode]
        log = (f'GPU_REQUEST device=0 precision={mode}\n'
               f'CUDA_OPEN_HF method=rohf precision={mode} scf=device jk=cuda\n'
               'CUDA_RESIDENT_SCF n=138 orbital_moduli=0\n')
        if moduli:
            log += 'CUDA Ozaki II GEMMul8 test moduli=0/20/20\n'
        log += cls.guess + f'CUDA_SCF_PHASE iteration_moduli={moduli} orbital_moduli=0\n' + cls.pair
        log += ('CUDA_SCF_PRECISION fast_evaluations=0 final_evaluations=1 '
                f'final_moduli={moduli} orbital_moduli=0 residual_moduli=0 residual_ozaki=0 residual_fp64=3 '
                'natural_moduli=0 natural_ozaki=0 natural_fp64=0 product_probes=0\n')
        log += cls.scf + cls.export
        return log

    def test_profiles(self):
        self.assertTrue(self.run_log(self.fast)['coverage'])
        uhf = self.fast.replace('rohf', 'uhf').replace('ROHF', 'UHF')
        self.assertTrue(self.run_log(uhf, method='uhf')['coverage'])
        for mode, moduli in (('accurate', 18), ('fp64', 0)):
            log = self.profile(mode)
            self.assertTrue(self.run_log(log, mode)['coverage'])
            self.assertFalse(self.run_log(log.replace(f'final_moduli={moduli}', 'final_moduli=14'), mode)['coverage'])
            if not moduli:
                self.assertFalse(self.run_log(log.replace('natural_moduli=0', 'natural_moduli=18'), mode)['coverage'])
                probe = ('CUDA_SCF_ROUTE m=512 n=512 k=512 op=NN add=0 fp64_us=100 ozaki_us=110 '
                         'error=1e-15 valid=1 moduli=0\n')
                self.assertFalse(self.run_log(log.replace('product_probes=0', 'product_probes=1') + probe, mode)['coverage'])

    def test_native_counts(self):
        two_steps = self.fast.replace('iterations=1', 'iterations=2').replace('natural_fp64=0', 'natural_fp64=4')
        self.assertTrue(self.run_log(two_steps)['coverage'])
        for before, after in (('residual_fp64=6', 'residual_fp64=4'), ('natural_fp64=4', 'natural_fp64=0'),
                              ('natural_fp64=4', ''), ('product_probes=0', '')):
            with self.subTest(before=before):
                self.assertFalse(self.run_log(two_steps.replace(before, after))['coverage'])

    def test_residency_and_correction(self):
        for before, after in (('scf=device', 'scf=host'), ('CUDA_RESIDENT_SCF', 'missing'),
                              ('iteration_h2d=0', 'iteration_h2d=152352'), ('iteration_d2h=24', 'iteration_d2h=152352'),
                              ('natural=device', 'natural=host'), ('CUDA_OPEN_REFERENCE', 'missing'),
                              ('CUDA_SCF_PRECISION', 'missing'), ('final_moduli=18', 'final_moduli=14'),
                              ('final_evaluations=1', 'final_evaluations=0'), ('jk_calls=4', 'jk_calls=2'),
                              ('iterations=1', 'iterations=3'), ('precision=fast', 'precision=accurate')):
            with self.subTest(before=before):
                self.assertFalse(self.run_log(self.fast.replace(before, after))['coverage'])
        self.assertFalse(self.run_log(self.fast + 'GPU_FALLBACK stage=rohf backend=cpu\n')['coverage'])

    def test_spin_contractions(self):
        for changed in ('rank=4 coulomb=1', 'rank=5 coulomb=0', ''):
            result = self.run_log(self.fast.replace('rank=4 coulomb=0', changed))
            self.assertTrue(result['convergence'])
            self.assertFalse(result['coverage'])

    def test_convergence(self):
        self.assertFalse(self.run_log(self.fast.replace('converged=1', 'converged=0'))['convergence'])
        self.assertFalse(self.run_log(self.fast.replace('5e-12', 'nan'))['convergence'])

    def test_verification(self):
        self.assertTrue(self.run_log(self.verify, 'fp64', verify=True)['coverage'])
        self.assertFalse(self.run_log(self.verify, 'fp64')['coverage'])
        for text in (self.verify.replace('F_beta', 'F_alpha'), self.verify + 'CUDA_RESIDENT_SCF n=138\n'):
            self.assertFalse(self.run_log(text, 'fp64', verify=True)['coverage'])
        with patch('sys.argv', ['check_li3', '--verify', '--precision', 'fast', '--output', 'unused']), \
                patch('sys.stderr', new_callable=StringIO) as err, self.assertRaises(SystemExit):
            main()
        self.assertIn('--verify only supports', err.getvalue())


class ProductCoverage(TestCase):
    def test_mixed_rhf_products(self):
        log = """GPU_REQUEST device=0 precision=accurate
CUDA Ozaki II GEMMul8 test moduli=0/20/20
CUDA_RESIDENT_SCF n=640 nocc=32 orbital_moduli=20
CUDA_SCF_PHASE iteration_moduli=18 orbital_moduli=18
CUDA_SCF_ROUTE m=640 n=32 k=640 op=NN add=0 fp64_us=200 ozaki_us=100 error=1e-15 valid=1 moduli=18
CUDA_SCF_ROUTE m=640 n=640 k=32 op=NT add=0 fp64_us=100 ozaki_us=180 error=2e-16 valid=1 moduli=0
CUDA_SCF_PRECISION fast_evaluations=0 final_evaluations=3 final_moduli=18 orbital_moduli=18 residual_moduli=18 residual_ozaki=6 residual_fp64=3 natural_moduli=0 natural_ozaki=0 natural_fp64=0 product_probes=2
"""
        def errors(text):
            return list(precision_errors(observe(text, [])['coverage'], 'accurate', 'rhf'))

        self.assertFalse(errors(log))
        self.assertTrue(errors(log.replace('residual_fp64=3', 'residual_fp64=0')))
        self.assertTrue(errors(log.replace('natural_fp64=0', 'natural_fp64=4')))
        self.assertTrue(errors(log.replace('m=640 n=640 k=32 op=NT', 'm=640 n=32 k=640 op=NN')))

    def test_adaptive_products(self):
        def valid(log):
            scope = observe(log, [])['coverage']
            return not list(precision_errors(scope, 'fast', 'rhf'))

        fast = OpenShell.fast.replace('n=138', 'n=512')
        route = ('CUDA_SCF_ROUTE m=512 n=512 k=512 op=NN add=0 fp64_us=100 ozaki_us=70 '
                 'error=1e-15 valid=1 moduli=18\n')
        two_steps = (fast.replace('iterations=1', 'iterations=2')
                     .replace('residual_moduli=0 residual_ozaki=0 residual_fp64=6',
                              'residual_moduli=18 residual_ozaki=4 residual_fp64=2')
                     .replace('natural_moduli=0 natural_ozaki=0 natural_fp64=0',
                              'natural_moduli=18 natural_ozaki=2 natural_fp64=2')
                     .replace('product_probes=0', 'product_probes=1') + route)
        self.assertTrue(valid(two_steps))
        rejected = fast.replace('product_probes=0', 'product_probes=1') + route.replace('moduli=18', 'moduli=0')
        self.assertTrue(valid(rejected.replace('ozaki_us=70', 'ozaki_us=98')))
        self.assertTrue(valid(rejected.replace('valid=1', 'valid=0')))
        for before, after in (('residual_moduli=18', 'residual_moduli=14'), ('residual_fp64=2', 'residual_fp64=1'),
                              ('natural_moduli=18', 'natural_moduli=0'), ('natural_ozaki=2', 'natural_ozaki=0'),
                              ('natural_fp64=2', ''), ('product_probes=1', 'product_probes=0'),
                              ('error=1e-15', 'error=1e-10'), ('valid=1', 'valid=0'),
                              ('ozaki_us=70', 'ozaki_us=95'), (route, ''), (route, route * 2)):
            with self.subTest(before=before):
                self.assertFalse(valid(two_steps.replace(before, after)))
