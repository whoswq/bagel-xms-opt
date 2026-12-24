"""Reject false positives in the standalone open-shell comparison."""
import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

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
            'CUDA_SCF_PRECISION fast_evaluations=1 final_evaluations=1 final_moduli=18 orbital_moduli=0\n' +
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

    def test_profiles(self):
        self.assertTrue(self.run_log(self.fast)['coverage'])
        uhf = self.fast.replace('rohf', 'uhf').replace('ROHF', 'UHF')
        self.assertTrue(self.run_log(uhf, method='uhf')['coverage'])
        for mode, moduli in (('accurate', 18), ('fp64', 0)):
            log = (f'GPU_REQUEST device=0 precision={mode}\n'
                   f'CUDA_OPEN_HF method=rohf precision={mode} scf=device jk=cuda\n'
                   'CUDA_RESIDENT_SCF n=138 orbital_moduli=0\n')
            if moduli:
                log += 'CUDA Ozaki II GEMMul8 test moduli=0/20/20\n'
            log += self.guess + f'CUDA_SCF_PHASE iteration_moduli={moduli} orbital_moduli=0\n' + self.pair
            log += ('CUDA_SCF_PRECISION fast_evaluations=0 final_evaluations=1 '
                    f'final_moduli={moduli} orbital_moduli=0\n') + self.scf + self.export
            self.assertTrue(self.run_log(log, mode)['coverage'])
            self.assertFalse(self.run_log(log.replace(f'final_moduli={moduli}', 'final_moduli=14'), mode)['coverage'])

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
