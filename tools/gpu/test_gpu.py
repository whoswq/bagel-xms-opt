"""Host-only regression tests for the GPU fixtures and acceptance rules."""
import json
import math
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from benchmark import check_backend, check_energy, gpu_options, matrix_checks, parse
from inputs import make
from research.analyze import summarize
from research.trace_pipeline import analyze, overlap


class BenchTests(unittest.TestCase):
    def test_pipeline_trace(self):
        self.assertEqual(overlap([(1, 5), (7, 12)], [(2, 3), (4, 8), (12, 13)]), 3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.sqlite'
            db = sqlite3.connect(path)
            db.executescript("""
                CREATE TABLE StringIds(id, value);
                INSERT INTO StringIds VALUES (1,'fold'),(2,'Kernel2'),(3,'transpose_blocks'),
                    (4,'undo_scaling_kernel'),(5,'assemble'),(6,'gemm_s8_test');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,streamId,shortName,demangledName);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,copyKind);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (19000000,24000000,1);
            """)
            for offset in [0, 10, 20]:
                for i, name in enumerate([1, 2, 4, 3, 2, 4, 5]):
                    begin = (offset+i)*1000000
                    db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?)',
                               (begin, begin+500000, 7, name, 6 if name == 2 else name))
            db.commit()
            db.close()
            row = analyze(path)
            self.assertEqual(row['H MMA'], 0.5)
            self.assertEqual(row['K MMA'], 0.5)
            self.assertEqual(row['H2D'], 4)
            self.assertEqual(row['H2D overlap main'], 2)
            self.assertEqual(row['main gaps'], 3)
            # The fused transform has neither a transpose nor an H undo kernel.
            with sqlite3.connect(path) as db:
                db.executescript("""
                    INSERT INTO StringIds VALUES (7,'void bagel::gpu::oz2::load_mma::multiply<...>'),
                        (8,'void bagel::gpu::rhf_gram::encode_half<...>'),
                        (9,'bagel::gpu::rhf_gram::panels(...)'), (10,'bagel::gpu::rhf_gram::restore(...)');
                    UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName=CASE start
                        WHEN 21000000 THEN 7 WHEN 22000000 THEN 8 WHEN 23000000 THEN 9
                        WHEN 25000000 THEN 10 ELSE demangledName END;
                    UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET shortName=demangledName WHERE demangledName>=7;
                """)
            db.close()
            row = analyze(path)
            for key in ('H fused', 'K encoding', 'K setup', 'K MMA', 'K CRT'):
                self.assertEqual(row[key], 0.5)
            self.assertNotIn('transpose_blocks', row)

    def test_geometries(self):
        for n in (1, 2, 4):
            mol = make(n)
            self.assertEqual(mol, make(n))
            self.assertEqual(Counter(a['atom'] for a in mol['geometry']),
                             {'C': 26*n, 'H': 20*n})
            self.assertEqual(mol['df_basis'], 'aug-cc-pvdz-jkfit')

    def test_energy_gate(self):
        self.assertEqual(check_energy(0., 1.e-12)['abs_fallback'], 1)
        self.assertEqual(check_energy(0., 1.01e-12)['failed'], 1)
        self.assertEqual(check_energy(-100., -100.+9.e-11)['failed'], 0)
        self.assertEqual(check_energy(-100., -100.+1.01e-10)['failed'], 1)
        self.assertEqual(check_energy(-100., -100.+1.01e-10, 1e-10)['failed'], 0)
        self.assertEqual(check_energy(-100., -100.+1.01e-8, 1e-10)['failed'], 1)
        for val in (math.nan, math.inf):
            self.assertEqual(check_energy(-1., val)['failed'], 1)

    def test_ozaki2_selection(self):
        fixture = dict(ozaki2=True, reference_metric=True)
        fp = gpu_options(fixture, 'fp64', False)
        self.assertFalse(fp['ozaki2'])
        self.assertFalse(fp['reference_metric'])
        oz = gpu_options(fixture, 'ozaki2', False)
        self.assertTrue(oz['ozaki2'] and oz['reference_metric'])
        self.assertFalse(oz['verify'])
        self.assertEqual(oz['df_storage'], 'auto')

    def test_rhf_backend_selection(self):
        fixture = dict(pipeline=True, ozaki2=True, reference_metric=True)
        for mode in ('dense', 'packed', 'stream', 'direct', 'auto', 'jk'):
            opt = gpu_options(fixture, mode, True)
            self.assertFalse(opt['pipeline'] or opt['ozaki2'])
            self.assertEqual(opt['integrals'], mode != 'jk')
        log = '  CUDA df_storage=packed integrals=cuda\n'
        check_backend(log, gpu_options({}, 'packed', True))
        check_backend(log, gpu_options({}, 'auto', False))
        for mode in ('stream', 'jk', 'ozaki2', 'pipeline'):
            with self.assertRaises(ValueError):
                check_backend(log, gpu_options({}, mode, False))
        for invalid in ('', log * 2, log.replace('packed', 'typo')):
            with self.assertRaises(ValueError):
                check_backend(invalid, gpu_options({}, 'auto', False))

    def test_rhf_storage_planner(self):
        source = Path(__file__).resolve().with_name('check_storage.cc')
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / 'check_storage'
            subprocess.run(['c++', '-std=c++11', '-Wall', '-Wextra', '-pedantic', '-I', source.parents[2],
                            source, '-o', binary], check=True)
            subprocess.run([binary], check=True)

    def test_resident_scf(self):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, Path(__file__).with_name('inputs.py'), folder], check=True)
            mol, hf = json.loads((Path(folder)/'tpe1-resident.json').read_text())['bagel']
            opt = mol['gpu']
            self.assertTrue(opt['resident_scf'] and opt['pipeline'] and opt['ozaki2'])
            self.assertEqual(gpu_options(opt, 'resident', False), opt)
            self.assertNotIn('resident_scf', gpu_options(opt, 'pipeline', False))
            self.assertNotIn('resident_scf', gpu_options(opt, 'dense', True))
            with self.assertRaises(ValueError):
                gpu_options(opt, 'resident', True)
        log = ('CUDA Ozaki II GEMMul8 3.5.7\nCUDA_RESIDENT_SCF n=41\n'
               'CUDA_PIPELINE pairs=861 resident=150 registered=0 spill_bytes=0\n'
               'CUDA_SCF_TRANSFERS iteration_h2d=0 iteration_d2h=628\n'
               'RHF_RESULT energy=-76 residual=9e-13 iterations=18')
        self.assertEqual(check_backend(log, opt)['resident_aux'], 150)
        stream = gpu_options(opt, 'resident-stream', False)
        spilled = log.replace('resident=150', 'resident=0').replace('bytes=0', 'bytes=40').replace('h2d=0', 'h2d=720')
        self.assertEqual(check_backend(spilled, stream)['iteration_h2d'], 720)
        for invalid in (log.replace('CUDA_RESIDENT_SCF', ''), log.replace('h2d=0', 'h2d=1'),
                        log.replace('d2h=628', 'd2h=242064'), spilled.replace('h2d=720', 'h2d=0')):
            with self.assertRaises(ValueError):
                check_backend(invalid, opt)
        with self.assertRaises(ValueError):
            check_backend(log, stream)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, Path(__file__).with_name('inputs.py'), folder], check=True)
            mol, hf = json.loads((Path(folder)/'tpe1-pipeline.json').read_text())['bagel']
            self.assertEqual(hf['diis_size'], 5)
            self.assertEqual(hf['thresh'], 1.e-12)
            opt = gpu_options(mol['gpu'], 'pipeline', False)
            self.assertEqual(opt, mol['gpu'])
            self.assertTrue(opt['pipeline'] and opt['integrals'] and opt['ozaki2'])
            for mode in ('ozaki2', 'fp64', 'jk'):
                self.assertFalse(gpu_options(opt, mode, False)['pipeline'])
            with self.assertRaises(ValueError):
                gpu_options(opt, 'pipeline', True)

    def test_pipeline_accounting(self):
        log = ('CUDA DF-RHF device=0 budget_bytes=1024\n'
               'CUDA Ozaki II GEMMul8 3.5.7 moduli=18/12/12\n'
               'CUDA_PIPELINE pairs=9 triangle=10 resident=2 spill_bytes=160 host_GBs=11.5\n'
               'CUDA 3-index and preparation 0.2\n'
               'CUDA_CODEC rank=1 cached_aux=2 code_bytes=256\n'
               'CUDA_JK seconds=0.5 peak_df_bytes=1024\n'
               'CUDA_JK seconds=0.4 peak_df_bytes=1024\n'
               'CUDA_JK seconds=0.1 peak_df_bytes=1024\n'
               'RHF_RESULT energy=-100 residual=8e-13 iterations=2')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'pipeline.log'
            path.write_text(log)
            row = summarize(path, -100.)
            self.assertEqual(row['warm_jk_mean_ms'], 100.)
            self.assertEqual(row['pipeline']['spill_bytes'], 160)
            self.assertEqual(row['cached_aux'], 2)
            self.assertNotIn('encoded_ld', row)
            path.write_text(log.replace('code_bytes=256', 'code_bytes=256 encoded_ld=832'))
            self.assertEqual(summarize(path, -100.)['encoded_ld'], 832)
            path.write_text(log.replace('code_bytes=256', 'code_bytes=256 encoded_ld=832 fused_cols=96'))
            self.assertEqual(summarize(path, -100.)['fused_cols'], 96)
            path.write_text('CUDA_METRIC source=cpu method=ozaki2 n=30 removed=2 cutoff=1e-8 total_s=0.38\n'
                            'CUDA metric inverse half 0.41\n' + log)
            row = summarize(path, -100.)
            self.assertEqual(row['metric_seconds'], 0.41)
            self.assertEqual(row['metric_inverse'], dict(source='cpu', method='ozaki2', n=30,
                                                        removed=2, cutoff=1e-8, total_s=0.38))
            path.write_text('CUDA_METRIC source=cpu method=projected_cholesky n=30 removed=2 '
                            'cutoff=1e-8 residual=1e-12 total_s=0.18\n'
                            'CUDA metric wait and SCF setup 0.10\n' + log)
            row = summarize(path, -100.)
            self.assertEqual(row['metric_wait_seconds'], 0.10)
            self.assertNotIn('metric_seconds', row)
            self.assertEqual(row['metric_inverse']['residual'], 1e-12)
            self.assertEqual(row['metric_inverse']['method'], 'projected_cholesky')
            self.assertNotIn('metric_fallback', row)
            path.write_text('CUDA projected Cholesky rejected, using full ozaki2_gemm metric\n' + log)
            self.assertTrue(summarize(path, -100.)['metric_fallback'])
            path.write_text(log.replace('budget_bytes=1024', 'budget_bytes=1023'))
            with self.assertRaises(ValueError):
                summarize(path, -100.)

    def test_tight_scf_threshold(self):
        log = ('CUDA DF-RHF device=0\nCUDA 3-index and preparation 1.25\n'
               'RHF_RESULT energy=-100 residual=8e-12 iterations=1')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'fp64.log'
            path.write_text(log)
            self.assertEqual(summarize(path, -100.)['failed'], 1)
            self.assertEqual(summarize(path, -100., threshold=1e-11)['failed'], 0)
            path.write_text(log.replace('8e-12', '8e-13'))
            self.assertEqual(summarize(path, -100.)['failed'], 0)

    def test_missing_or_wrong_backend(self):
        result = 'RHF_RESULT energy=-1.000000000000001 residual=8e-12 iterations=1'
        self.assertEqual(parse(result, False, False)['iterations'], 1)
        for log in ('', result, 'CUDA DF-RHF device=0\n', 'CUDA DF-RHF device=0\n'+result+'\nEXCEPTION RAISED'):
            with self.assertRaises(ValueError):
                parse(log, True, False)
        with self.assertRaises(ValueError):
            parse('CUDA DF-RHF device=0\n'+result, True, True)

    def test_rhf_verification_records(self):
        row = '  GPU_CHECK F error=4.4e-11 abs_fallback=0 failed=1'
        failed = row+'\n  ERROR: EXCEPTION RAISED: '+row+'\n'
        self.assertEqual(matrix_checks(failed), [('F', '0', '1')])
        with self.assertRaisesRegex(ValueError, 'GPU_CHECK F'):
            parse(failed, True, True)
        header = 'CUDA DF-RHF device=0\nCUDA df_storage=dense integrals=cpu\n'
        step = ''.join(f'  GPU_CHECK {name} error=0 abs_fallback=0 failed=0\n' for name in 'JKF')
        result = 'RHF_RESULT energy=-1 residual=1e-13 iterations=1'
        self.assertEqual(parse(header+step*2+result, True, True)['checks'], 6)
        with self.assertRaises(ValueError):
            parse(header+step+result, True, True)


if __name__ == '__main__':
    unittest.main()
