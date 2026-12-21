"""Boundary checks for the fixed-archive XMS-CASPT2 benchmark."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bench
from check_results import check_device, check_df


LOG = """using 4 threads per process
METHOD: LOAD_REF 0.20
SS-SR internal contraction is used
MO integral evaluation 0.02
RDM + denominator evaluation 0.12
 # aibj arbs arbi airj risj airs arst rist Etot error time
CASPT2 aibj Schur elimination active
CASPT2 A1 pure-orthogonal inter-sector residual active
CASPT2 state-parallel: 2 teams x 2 inner threads
 0 0.0003080 0.06
 1 -0.1 -0.2 -0.3 0 0 0 0 0 -0.6 0.0000000 0.11
 0 0.0001080 0.06
 1 -0.1 -0.2 -0.3 0 0 0 0 0 -0.6 0.0000000 0.11
CASPT2_ITER_PROFILE iters=4 total=0.5s exec_q=0.15 diag=0.0 solver=0.35
CASPT2_ITER_DETAIL tag=energy_ortho sol_project=0.20 sol_small=0.01 sol_combine=0.13
CASPT2 energy evaluation 0.31
XMS-CASPT2 rotation matrix
CASPT2_ENERGY_FULLPREC state=0 E=-7.000000000007
CASPT2_ENERGY_FULLPREC state=1 E=-6.999999999993
METHOD: SMITH 0.58
BAGEL_RMA_SCRATCH totals allocations=1 live_bytes=0
"""
EXTRA = """SS-SR: diagonal-only rdm4f + exact canonical 3-pair RDM34F
CASPT2_GPU_RDM bytes=1024
CASPT2_GPU_SUBSPACE state=0
CASPT2_STATE state=0 iters=2 residual=1e-11 converged=1 gpu_steps=2
CASPT2_STATE state=1 iters=2 residual=2e-11 converged=1 gpu_steps=0
"""


class BenchmarkTests(unittest.TestCase):
    def test_df_handoff(self):
        audit = ' failed=0 abs_fallback=0 max_abs=1e-13 max_rel=1e-14 checked='
        detail = ' backend=cuda bytes=10 reason=none' + audit
        log = (LOG + 'CASPT2_GPU_FOCK source=casscf host_ao=0' + detail + '3\n'
               + 'CASPT2_GPU_K2EXT device_factors=1' + detail + '1\n'
               + 'CASPT2_GPU_OZAKI mode=check backend=ozaki reason=none calls=1' + audit + '1\n'
               + 'CASPT2_SHARED_SOURCE states=2 elements=24 checked=1 failed=0 abs_fallback=0 diff=0\n')
        def check(text):
            return check_df(bench.parse(text, 2), True, True, 'check')
        self.assertEqual(check(log)['FOCK']['checked'], 3)
        for key, value in [('host_ao=0', 'host_ao=1'), ('device_factors=1', 'device_factors=0'),
                           ('checked=3', 'checked=2'), ('calls=1', 'calls=0'), ('diff=0', 'diff=nan'),
                           ('states=2', 'states=1'), ('elements=24', 'elements=0'),
                           ('source=casscf', 'source=host'), ('failed=0', 'failed=1')]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                check(log.replace(key, value))
        upload = log.replace('source=casscf host_ao=0', 'source=host host_ao=1')
        with self.assertRaises(ValueError):
            check_df(bench.parse(upload, 2), True, False, 'check')
        upload += 'CASPT2_GPU_WHITE' + audit + '1\n'
        self.assertEqual(check_df(bench.parse(upload, 2), True, False, 'check')['WHITE']['checked'], 1)

    def test_resident_coverage(self):
        prefix = 'CASPT2_GPU_'
        audit = ' bytes=32 reason=none failed=0 abs_fallback=0 max_abs=1e-14 checked='
        lines = [prefix + 'RDM bra=0 backend=cuda panels=3' + audit + '3',
                 prefix + 'SUBSPACE state=0 steps=2' + audit + '52',
                 prefix + 'RESIDUAL state=0 steps=2' + audit + '14']
        run = dict(states_Eh=[-1.], iters=[2], paths=dict(gpu_steps=[2], gpu=lines))
        stats = check_device(run, gram=True, verify=True, residual=True)
        self.assertEqual(stats['RESIDUAL']['checked'], 14)
        extra = [prefix + 'K2EXT backend=cuda pairs=8 aux=3 max_rel=1e-15' + audit + '1',
                 prefix + 'DENOM dim=32 jobs=2 solved=2' + audit + '4',
                 prefix + 'SCHUR state=0' + audit + '8']
        run['paths']['gpu'] = lines + extra
        stats = check_device(run, True, True, True, extended=True)
        self.assertEqual(stats['SCHUR']['checked'], 8)
        for bad in (extra[:-1], extra[1:], extra + extra[-1:],
                    [x.replace('solved=2', 'solved=1') for x in extra],
                    [x.replace('checked=8', 'checked=7') for x in extra],
                    [x.replace('max_rel=1e-15', 'max_rel=inf') for x in extra]):
            run['paths']['gpu'] = lines + bad
            with self.assertRaises(ValueError):
                check_device(run, True, True, True, extended=True)
        for before, after in [('steps=2', 'steps=1'), ('checked=14', 'checked=13'),
                              ('checked=52', 'checked=51'), ('max_abs=1e-14', 'max_abs=nan'),
                              ('reason=none', 'reason=budget'), ('failed=0', 'failed=1')]:
            run['paths']['gpu'] = [s.replace(before, after) for s in lines]
            with self.subTest(field=before), self.assertRaises(ValueError):
                check_device(run, True, True, True)
        for invalid in (lines[:-1], lines + lines[-1:]):
            run['paths']['gpu'] = invalid
            with self.assertRaises(ValueError):
                check_device(run, True, True, True)
        # The legacy device solver may still fit when the residual does not.
        run['paths']['gpu'] = lines[:-1] + [prefix + 'RESIDUAL state=0 steps=0 bytes=0 reason=budget '
                                            'checked=0 failed=0 abs_fallback=0 max_abs=0']
        check_device(run, True, True, True, 'budget')
        with self.assertRaises(ValueError):
            check_device(run, True, True, True)

        run['paths']['gpu_steps'] = [0]
        run['paths']['gpu'] = [lines[0], prefix + 'SUBSPACE state=0 steps=0 bytes=0 reason=budget '
                              'checked=0 failed=0 abs_fallback=0 max_abs=0']
        with self.assertRaises(ValueError):
            check_device(run, True, True, True, 'budget')

    def test_optional_stages(self):
        stages = ('CASPT2_MO_PROFILE fock=0.01 k2ext=0.01\n'
                  'CASPT2_RDM_PROFILE cache=0.02 contractions=0.05 append=0.03 other=0.01 diagonalize=0.01\n')
        self.assertNotIn('fock', bench.parse(LOG, 2)['seconds'])
        self.assertEqual(bench.parse(LOG + stages, 2)['seconds']['contractions'], .05)
        for malformed in (stages * 2, stages.replace('fock=0.01', 'fock=-1'), stages.replace('append=', 'x=')):
            with self.assertRaises(ValueError):
                bench.parse(LOG + malformed, 2)

    def test_diagnostics(self):
        ref = bench.parse(LOG, 2)
        self.assertIsNone(ref['final_residuals'])
        self.assertEqual(ref['gaps_Eh'][0], -6.999999999993 - (-7.000000000007))
        run = bench.parse(LOG.replace('0.0001080', '0.0001081') + EXTRA, 2, True)
        self.assertEqual(run['iters'], [2, 2])
        self.assertEqual(run['paths']['gpu_steps'], [2, 0])
        self.assertEqual(len(run['paths']['gpu']), 2)
        self.assertEqual(run['final_residuals'], [1e-11, 2e-11])
        result = bench.compare(ref, run)['iterations']
        self.assertEqual(result['common_unconverged_state_steps'], 2)
        self.assertAlmostEqual(result['max_displayed_residual_difference'], 1e-7)
        self.assertIsNone(result['states_Eh'])

    def test_independent_gap_threshold(self):
        ref = bench.parse(LOG, 2)
        run = bench.parse(LOG.replace('-7.000000000007', '-7.000000000807')
                          .replace('-6.999999999993', '-6.999999999193'), 2)
        result = bench.compare(ref, run)
        self.assertEqual(result['states']['failed'], 0)
        self.assertEqual(result['gaps']['failed'], 1)

    def test_invalid(self):
        for before, after in [('residual=1e-11', 'residual=1e-10'), ('converged=1', 'converged=0'),
                              ('gpu_steps=2', 'gpu_steps=3'), ('-7.000000000007', 'nan'),
                              ('bytes=1024', 'bytes=1024 failed=1'),
                              ('bytes=1024', 'bytes=1024 reason=nonfinite'),
                              ('state=1 E=', 'state=0 E='), ('iters=4', 'iters=5'),
                              (' 1 -0.1', ' 2 -0.1'), ('0.0003080', 'inf'),
                              ('live_bytes=0', 'live_bytes=8'), ('solver=0.35', 'solver=-1'),
                              ('METHOD: LOAD_REF', 'Convergence not reached\nMETHOD: LOAD_REF')]:
            with self.subTest(field=before), self.assertRaises(ValueError):
                bench.parse((LOG + EXTRA).replace(before, after), 2, True)
        with self.assertRaises(ValueError):
            bench.parse(LOG, 2, True)

    def test_launch_and_recheck(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'test'
            archive.mkdir()
            (archive / 'ref.archive').write_text('test')
            (archive / 'table.bgcsf').write_text('test')
            exe = root / 'BAGEL'
            exe.write_text("#!/bin/sh\ncat <<'EOF'\n" + LOG + EXTRA + "EOF\n")
            exe.chmod(0o700)
            out = root / 'runs'
            args = ['bench.py', str(root), str(out), '--cases', 'test:2', '--repeat', '2', '--csf',
                    '--variant', f'a={exe}', '--variant', f'b={exe}', '--options', 'b={"gpu_subspace":true}']
            with patch('sys.argv', args):
                self.assertEqual(bench.main(), 0)
            report = (out / 'results.json').read_text()
            self.assertNotIn(tmp, report)
            case = json.loads(report)['cases']['test']
            self.assertEqual(list(case['runs']), ['a.0', 'b.0', 'b.1', 'a.1'])
            self.assertEqual(case['medians']['b']['samples'], 2)
            task = json.loads((out / 'test' / 'b.0' / 'job.json').read_text())['bagel'][1]
            self.assertEqual(task['ci_basis'], 'csf')
            self.assertTrue(task['smith_opt']['gpu_subspace'])
            (out / 'test' / 'b.0' / 'run.log').write_text('')
            with patch('sys.argv', args + ['--audit']):
                self.assertEqual(bench.main(), 1)

            args = ['bench.py', str(root), str(root / 'three'), '--cases', 'test:2', '--repeat', '3',
                    '--csf', '--gpu-residual', str(exe), '--verify', '--gpu-memory-mb', '1']
            with patch('sys.argv', args):
                self.assertEqual(bench.main(), 0)
            report = json.loads((root / 'three' / 'results.json').read_text())
            gpu = dict(gpu_rdm=True, gpu_subspace=True, gpu_verify=True, gpu_device_mib=1)
            self.assertEqual(report['options'], dict(cpu={}, gpu=gpu, resident=dict(gpu, gpu_residual=True)))
            self.assertEqual(list(report['cases']['test']['runs']),
                             ['cpu.0', 'gpu.0', 'resident.0', 'gpu.1', 'resident.1', 'cpu.1',
                              'resident.2', 'cpu.2', 'gpu.2'])


if __name__ == '__main__':
    unittest.main()
