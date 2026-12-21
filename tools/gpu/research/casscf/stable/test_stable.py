"""Offline acceptance tests. No reference values are taken from an older suite."""
import csv
import json
from collections import Counter
import math
from pathlib import Path
import runpy
import sqlite3
import struct
import tempfile
import unittest
from unittest.mock import patch

import audit
import profile_ci
import run
import settings


class Inputs(unittest.TestCase):
    def test_public_report(self):
        gpu = 'GPU-00000000-0000-0000-0000-000000000000'
        sample = dict(gpu=f'test, {gpu}, driver', device=dict(name='test', uuid=gpu),
                      note=str(Path.home()/'example'))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'report.json'
            settings.write_report(path, [sample])
            data = path.read_text()
        self.assertNotIn(gpu, data)
        self.assertNotIn(str(Path.home())+'/', data)
        self.assertIn('test, driver', data)
        self.assertEqual(sample['device']['uuid'], gpu)

    def test_cpu_gpu_model(self):
        expected = {'watertz': (5, 8, 8, 'cc-pvtz'), 'fulvene': (3, 6, 6, 'cc-pvdz'),
                    'ox': (8, 12, 10, 'aug-cc-pvdz'), 'oxirane': (3, 6, 7, 'aug-cc-pvtz'),
                    'dz': (5, 10, 10, 'cc-pvdz'), 'tpe': (3, 10, 10, 'aug-cc-pvdz'),
                    'naphthalene': (3, 10, 10, 'aug-cc-pvtz'), 'rpsb6': (3, 12, 12, 'cc-pvdz')}
        files = {p.stem for p in (settings.HERE / 'inputs').glob('*.json')}
        self.assertEqual(files, expected.keys())
        self.assertEqual(files, settings.CASES.keys())
        self.assertEqual(settings.CASES['naphthalene'].reference_threads, 4)
        for name, model in expected.items():
            job = settings.template(name)
            mol, hf, guess, cas = job['bagel']
            self.assertEqual((cas['nstate'], guess['nelec'], guess['nact'], mol['basis']), model)
            self.assertEqual(mol['df_basis'], mol['basis'] + '-jkfit')
            self.assertEqual(hf['charge'], int(name == 'rpsb6'))
            self.assertNotIn('active', cas)
            self.assertTrue(guess['targets'])
            self.assertTrue(mol.pop('gpu')['enabled'])
            hf['compensated_df'] = True
            self.assertEqual(job, settings.template(name, False))

    def test_rpsb6_is_cis(self):
        mol, hf, g, _ = settings.template('rpsb6')['bagel']
        atoms = mol['geometry']
        self.assertEqual(len(atoms), 54)
        self.assertEqual(Counter(a['atom'] for a in atoms), {'C': 21, 'N': 1, 'H': 32})
        self.assertTrue(mol['angstrom'])
        self.assertEqual(hf['charge'], 1)
        chain = [*range(9, 21), 2, 1]
        self.assertEqual(g['targets'], [dict(type='pi', atoms=[chain[i]], plane=chain[i-1:i+2])
                                        for i in range(1, 13)])
        # Project C10 and C13 onto the plane perpendicular to C11=C12.
        p, a, b, q = (atoms[i-1]['xyz'] for i in (15, 16, 17, 18))
        def diff(u, v):
            return [x-y for x, y in zip(u, v)]
        def dot(u, v):
            return sum(x*y for x, y in zip(u, v))
        axis = diff(b, a)
        def project(v):
            return diff(v, [d * dot(v, axis) / dot(axis, axis) for d in axis])
        left, right = project(diff(p, a)), project(diff(q, b))
        angle = math.acos(dot(left, right)/(math.hypot(*left)*math.hypot(*right)))
        self.assertAlmostEqual(math.degrees(angle), 1.953, places=2)

    def test_matching_thresholds(self):
        shared = runpy.run_path(str(settings.HERE.parents[2] / 'benchmark.py'))
        self.assertEqual((settings.FINAL_EH, settings.STEP_REL, settings.STEP_ABS_EH),
                         (shared['ENERGY_ATOL_EH'], shared['STEP_ENERGY_RTOL'], shared['STEP_ENERGY_ATOL_EH']))
        self.assertEqual((settings.FINAL_EH, settings.STEP_REL, settings.STEP_ABS_EH), (1.e-9, 1.e-10, 1.e-11))

    def test_csf_table_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cas12-12.bgcsf'
            path.write_bytes(struct.pack('<8s3Q', b'BGCSF01\n', 12, 6, 6))
            self.assertEqual(settings.job('rpsb6', True, path.parent)['bagel'][-1]['csf_table'], str(path))
            path.write_bytes(struct.pack('<8s3Q', b'BGCSF01\n', 12, 5, 5))
            with self.assertRaises(ValueError):
                settings.job('rpsb6', True, path.parent)


class Acceptance(unittest.TestCase):
    def test_memory_trace(self):
        with sqlite3.connect(':memory:') as db:
            self.assertEqual(profile_ci.memory_stats(db), {})
            db.executescript("""
                CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id, name);
                INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1, 'CUDA_MEMCPY_KIND_HTOD');
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (copyKind, bytes);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1, 32), (1, 64);
                CREATE TABLE ENUM_CUDA_MEM_KIND (id, name);
                INSERT INTO ENUM_CUDA_MEM_KIND VALUES (2, 'CUDA_MEMOPR_MEMORY_KIND_DEVICE');
                CREATE TABLE CUDA_GPU_MEMORY_USAGE_EVENTS (start, bytes, memoryOperationType, memKind);
                INSERT INTO CUDA_GPU_MEMORY_USAGE_EVENTS VALUES
                    (0, 1024, 0, 2), (1, 1024, 1, 2), (2, 256, 0, 2),
                    (4, 128, 0, 2), (5, 256, 1, 2), (6, 128, 1, 2);
                CREATE TABLE StringIds (id, value);
                INSERT INTO StringIds VALUES (1, 'ci_sigma::pack_rows');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, demangledName);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (3, 1);
            """)
            stats = profile_ci.memory_stats(db)
            self.assertEqual(stats['copies']['CUDA_MEMCPY_KIND_HTOD'], dict(calls=2, bytes=96))
            self.assertEqual(stats['device_peak_bytes'], 1024)
            self.assertEqual(stats['peak_from_csf_pack_bytes'], 384)
            db.execute('DELETE FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE start=6')
            with self.assertRaises(ValueError):
                profile_ci.memory_stats(db)

    def test_launch_times(self):
        with sqlite3.connect(':memory:') as db:
            db.executescript("""
                CREATE TABLE StringIds (id, value);
                INSERT INTO StringIds VALUES (1, 'first'), (2, 'second');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (demangledName, correlationId, start, end);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2, 22, 20, 5020), (1, 11, 100, 150);
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (correlationId, start, end);
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (11, 0, 2000000), (22, 0, 10), (33, 0, 8000000);
            """)
            self.assertEqual(profile_ci.launch_times(db), [
                dict(kernel='first', host_ms=2., device_ms=.00005),
                dict(kernel='second', host_ms=.00001, device_ms=.005)])

    def test_kernel_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / 'trace.sqlite'
            with sqlite3.connect(trace) as db:
                db.executescript("""
                    CREATE TABLE TARGET_INFO_GPU (id, name, uuid);
                    INSERT INTO TARGET_INFO_GPU VALUES (0, 'GPU', 'abc'), (1, 'GPU', 'def');
                    CREATE TABLE StringIds (id, value);
                    INSERT INTO StringIds VALUES (1, 'foo<float>'), (2, 'foo<double>'), (3, 'other');
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId, demangledName, start, end);
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                        (0, 1, 10, 20), (0, 1, 11, 21), (0, 2, 21, 28), (0, 3, 28, 33);
                """)
                record = profile_ci.kernels(trace, ['foo'])
                self.assertEqual(record['launches'], 4)
                self.assertEqual(record['selected']['foo']['calls'], 3)
                self.assertAlmostEqual(record['selected']['foo']['seconds'] * 1.e9, 27)
                with self.assertRaises(ValueError):
                    profile_ci.kernels(trace, ['unknown'])
                db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1, 1, 15, 18)')
                db.commit()
                with self.assertRaises(ValueError):
                    profile_ci.kernels(trace)

    @patch.object(audit, 'read_guess', return_value={'sources': ['avas'] * 10})
    def test_short_tpe_only_changes_macro_limit(self, read_guess):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root / 'cas10-10.bgcsf'
            table.write_bytes(struct.pack('<8s3Q', b'BGCSF01\n', 10, 5, 5))
            spec = settings.job('tpe', True, root)
            spec['bagel'][-1]['maxiter'] = 3
            self.assertEqual(spec, profile_ci.short_tpe(root))
            settings.write(root / 'input.json', spec)
            log = ('using 4 threads per process\nNumber of basis functions: 778\n'
                   'CUDA DF-RHF device=0 n=778 aux=2876\nCUDA_RESIDENT_SCF\n'
                   'SCF iteration converged.\nRHF_RESULT energy=-996 residual=1e-12 iterations=27\n')
            ci = 'NATIVE_CSF_FCI_DONE roots=3 iterations=19 true_max_rms=1e-11 threshold=1e-10\n'
            for i in range(3):
                log += ci + f'STEP_RESULT {i} -11 -10 -9\nSTEP_RMS {i} 1e-5 1e-11\nMACRO_WALL {i} 1.5\n'
            log += 'ERROR: EXCEPTION RAISED:  Max iteration reached during the second-order optimization.\n'
            path = root / 'profile.log'
            path.write_text(log)
            self.assertFalse(profile_ci.check_short(root)['converged'])
            read_guess.assert_called_once()
            for bad in (log + 'CAS_FINAL 2\n', log.replace('STEP_RESULT 1', 'missing'), log + 'EXCEPTION RAISED: unexpected\n',
                        log + 'STEP_RMS 3 1e-5 1e-11\n', log.replace('CUDA_RESIDENT_SCF', ''),
                        log.replace('residual=1e-12', 'residual=1e-10'), log + ci, log.replace('iterations=19', 'iterations=101')):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    profile_ci.check_short(root)
            with self.assertRaises(ValueError):
                profile_ci.measure(root, 'tpe', 1)

    def test_profile_comparison(self):
        sample = dict(steps=[1, 2, 3, 0], solver=[('incremental', 'split', 'fused')], solves=2,
                      iterations=8, images=22, dense_solves=0, fallbacks=0)
        a = dict(metadata=dict(gpu='a', binary='one'), samples=[sample],
                 cpu_logs={'reference': 'reference-run'}, medians={'casscf_s': 6})
        b = dict(a, metadata=dict(gpu='a', binary='two'), medians={'casscf_s': 4})
        self.assertEqual(profile_ci.compare(a, b)['elapsed_ratios']['casscf_s'], 1.5)
        self.assertTrue(profile_ci.compare(a, b)['same_ci_work'])
        self.assertFalse(profile_ci.compare(a, dict(b, samples=[dict(sample, images=12)]))['same_ci_work'])
        with self.assertRaises(ValueError):
            profile_ci.compare(a, dict(b, metadata=dict(gpu='b')))
        with self.assertRaises(ValueError):
            profile_ci.compare(a, dict(b, cpu_logs={'reference':'other'}))
        with self.assertRaises(ValueError):
            profile_ci.compare(a, dict(b, samples=[]))

    def test_absolute_limit_and_independent_gaps(self):
        cpu = dict(rhf_Eh=-996., states_Eh=[-997., -996., -995.])
        gpu = dict(rhf_Eh=-996.+2.e-9, states_Eh=[-997.+7.e-10, -996.-7.e-10, -995.])
        result = audit.summarize(audit.compare(cpu, gpu, 3))
        self.assertEqual([result[k]['failed'] for k in ('rhf', 'states', 'gaps')], [1, 0, 1])
        self.assertTrue(all(r['abs_fallback'] == 0 for r in result.values()))
        cpu = dict(rhf_Eh=0., states_Eh=[0.])
        self.assertFalse(any(row['failed'] for row in audit.compare(cpu, dict(cpu, rhf_Eh=1e-9), 1)))
        above = math.nextafter(1.e-9, math.inf)
        self.assertEqual(sum(row['failed'] for row in audit.compare(cpu, dict(cpu, rhf_Eh=above), 1)), 1)

    def test_missing_and_nonfinite(self):
        cpu = dict(rhf_Eh=-1., states_Eh=[-1., -.5, -.2])
        self.assertEqual(sum(r['failed'] for r in audit.compare(cpu, None, 3)), 7)
        for roots in ([-1., -.5], [-1., -.5, math.inf], [-1., -.5, math.nan]):
            with self.assertRaises(ValueError):
                audit.compare(cpu, dict(cpu, states_Eh=roots), 3)

    def test_trajectory(self):
        steps = audit.trajectory({0: [0., 0.], 1: [-99., -99.], 2: [0., 1.]},
                                 {0: [8.e-13, 0.], 1: [-99.+2.e-9, -99.-2.e-9], 3: [0., 0.]})
        self.assertEqual(steps['states']['common_steps'], 2)
        self.assertEqual(steps['states']['indices'], [])
        self.assertEqual(steps['gaps']['indices'], [1])
        self.assertEqual(steps['states']['abs_fallback'], 1)

    def test_step_floor_does_not_change_fixed_tolerance(self):
        beyond = math.nextafter(1.e-11, math.inf)
        result = audit.trajectory({0: [0., 0.], 1: [0., 0.]},
                                  {0: [0., 1.e-11], 1: [0., beyond]})
        for key in ('states', 'gaps'):
            self.assertEqual(result[key]['indices'], [1])
            self.assertEqual(result[key]['abs_fallback'], 1)
        self.assertEqual(settings.FIXED_TOL, 1.e-12)


class RunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.csf = self.root / 'cas6.bgcsf'
        self.csf.write_bytes(struct.pack('<8s3Q', b'BGCSF01\n', 6, 3, 3))

    def fixture(self, tag, *, old=None, new=None, threads=4):
        folder = self.root / tag
        folder.mkdir()
        gpu = '-gpu-' in tag
        spec = settings.job('fulvene', gpu, self.root)
        settings.write(folder / 'input.json', spec)
        env = dict(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), CUDA_VISIBLE_DEVICES='0' if gpu else '')
        meta = dict(platform='test', cpus=list(range(threads)), settings=env, gpu='device' if gpu else None,
                    binary=dict(name='probe', bytes=12), table=settings.file_record(self.csf))
        settings.write(folder / 'metadata.json', meta)
        settings.write(folder / 'guess.json', dict(
            rhf_energy=-10, nclosed=18, active_occupied=3, active_virtual=3, threshold=.2, nelec=6, nact=6,
            external=90, orthogonality_error=1e-13, density_error=1e-14, rotation_error=2e-15, seconds=.01,
            orbitals=[dict(mo=i+1, energy=i-20, weight=.5, occupation=2 if i < 21 else 0, source='avas')
                      for i in range(114)]))
        (folder / 'time.txt').write_text('1.82 2.22 0.3 62 0')
        text = '''using 4 threads per process
Number of basis functions: 114
SCF iteration converged.
RHF_RESULT energy=-10 residual=1e-12 iterations=16
METHOD: MOLECULE 0.1
METHOD: HF 0.2
METHOD: ACTIVE_GUESS 0.01
NATIVE_CSF_FCI_DONE roots=3 iterations=7 true_max_rms=1e-11 threshold=1e-10
STEP_RESULT 0 -11 -10 -9
STEP_RMS 0 1e-4 1e-11
NATIVE_CSF_FCI_DONE roots=3 iterations=4 true_max_rms=1e-12 threshold=1e-10
STEP_RESULT 1 -12 -10 -9
STEP_RMS 1 1e-11 1e-12
CAS_FINAL 1 1e-11 -12 -10 -9
Second-order optimization converged.
[CASOPT_PROF] macros=2 micros=3 fci_xform=0.2s fci_rdm=0.2s fock_q=0.3s denom=0.1s micro=0.5s upd=0.1s semi=0.02s
METHOD: CASSCF 1.42
'''
        if gpu:
            text += '''CUDA DF-RHF device=0 n=114 aux=558
CUDA_RESIDENT_SCF
CUDA_CASSCF energies -12 -10 -9
CUDA_CI rows=175 states=3 solves=2 iterations=6 davidson_images=10 dense_solves=0 spectral_schur=0 davidson_restarts=1
CUDA_CI_PLAN rows=175 roots=3 capacity=63 solver=incremental gram=split rotation=fused
CUDA_CAS_HESSIAN steps=3
CUDA_CAS_ERI checked=1296 block=384 balanced=1 norm_error=2e-15 abs_fallback=0 failed=0
'''
        else:
            text += 'CPU RHF compensated DF reference\nNumber of auxiliary basis functions: 558\n'
        text = text.replace('using 4 threads', f'using {threads} threads')
        (folder / 'run.log').write_text(text.replace(old, new) if old else text)
        settings.write(folder / 'exit.json', dict(code=0, log_bytes=(folder / 'run.log').stat().st_size))
        return folder

    def test_host_df_pipeline(self):
        marker = 'CUDA_CAS_RAW_HITS 0 rotations=0 core=1 eri=0 staged=0'
        folder = self.fixture('fulvene-gpu-1', old='CUDA_CAS_ERI', new=marker)
        with self.assertRaises(ValueError):
            audit.read_run(folder, 'fulvene', True)
        spec = settings.job('fulvene', True, self.root)
        task = dict(title='smith')
        spec['bagel'].append(task)
        (folder / 'input.json').write_text(json.dumps(spec))
        self.assertIsNone(audit.read_run(folder, 'fulvene', True, post_casscf=task)[0]['eri'])
        with self.assertRaises(ValueError):
            audit.read_run(folder, 'fulvene', True, post_casscf=dict(title='other'))
        path = folder / 'run.log'
        path.write_text(path.read_text().replace('eri=0', 'eri=1'))
        with self.assertRaisesRegex(ValueError, 'Missing ERI audit'):
            audit.read_run(folder, 'fulvene', True, post_casscf=task)

    def test_profile_measure(self):
        self.fixture('fulvene-cpu')
        self.fixture('fulvene-gpu-1')
        record = profile_ci.measure(self.root, 'fulvene', 1)['samples'][0]
        self.assertEqual(record['max_rss_KiB'], 62)
        self.assertIsNone(record['tracked_peak_bytes'])
        self.assertEqual(record['solver'], [('incremental', 'split', 'fused')])
        self.assertEqual((record['restarts'], record['images'], record['iterations']), (1, 10, 6))
        with self.assertRaises(ValueError):
            profile_ci.measure(self.root, 'fulvene', 2)

    def test_explicit_extrapolation(self):
        self.fixture('fulvene-cpu')
        gpu = self.fixture('fulvene-gpu-1')
        enabled = settings.job('fulvene', True, self.root, True)
        (gpu / 'input.json').write_text(json.dumps(enabled))
        for option, expected in ((None, False), ('gpu', True), ('both', False)):
            result, _ = audit.case_report(self.root, 'fulvene', 1, option)
            self.assertEqual(result['accuracy_ok'], expected)
        with self.assertRaises(ValueError):
            profile_ci.measure(self.root, 'fulvene', 1)
        self.assertEqual(profile_ci.measure(self.root, 'fulvene', 1, True)['samples'][0]['extrapolated_steps'], 0)
        enabled['bagel'][-1]['thresh'] *= 10
        (gpu / 'input.json').write_text(json.dumps(enabled))
        self.assertFalse(audit.case_report(self.root, 'fulvene', 1, 'gpu')[0]['accuracy_ok'])

    def test_extrapolation_log_and_ordering(self):
        gpu = self.fixture('fulvene-gpu-1', old='STEP_RESULT 0 -11',
                           new='CASOPT_ORBITAL_EXTRAPOLATION macro=0 span=2 scale=1.5\nSTEP_RESULT 0 -9')
        with self.assertRaisesRegex(ValueError, 'Unexpected extrapolated'):
            audit.read_run(gpu, 'fulvene', True)
        (gpu / 'input.json').write_text(json.dumps(settings.job('fulvene', True, self.root, True)))
        run, _ = audit.read_run(gpu, 'fulvene', True, True)
        self.assertEqual(run['extrapolated_macros'], [0])
        self.assertLess(run['minimum_adjacent_gap_Eh'], 0.)

    def test_partial_then_complete(self):
        self.fixture('fulvene-cpu')
        self.fixture('fulvene-gpu-1', old='STEP_RESULT 0 -11', new='STEP_RESULT 0 -9')
        d, _ = audit.case_report(self.root, 'fulvene', 1)
        self.assertTrue(d['accuracy_ok'])
        self.assertFalse(d['performance_ready'])
        self.assertEqual(d['runs']['fulvene-gpu-1']['intermediate']['fulvene-cpu']['states']['steps_over'], 1)
        for i in range(2, 6):
            self.fixture(f'fulvene-gpu-{i}')
        result = audit.audit(self.root, self.root / 'report', ['fulvene'])['fulvene']
        self.assertTrue(result['performance_ready'])
        self.assertEqual(result['energy_atol_Eh'], 1.e-9)
        self.assertEqual(result['gpu_complete'], 5)
        self.assertEqual(result['checks']['gaps']['count'], 15)
        with (self.root / 'report/differences.csv').open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 35)

    def test_direct_comparison_and_changed_files(self):
        other = self.root / 'copy'
        other.write_bytes(self.csf.read_bytes())
        self.assertTrue(settings.same_file(self.csf, other))
        other.write_bytes(b'x' * self.csf.stat().st_size)
        self.assertFalse(settings.same_file(self.csf, other))
        folder = self.fixture('fulvene-gpu-1')
        (folder / 'run.log').write_text('incomplete')
        with self.assertRaisesRegex(ValueError, 'Truncated log'):
            audit.read_run(folder, 'fulvene', True)
        cpu = self.fixture('fulvene-cpu')
        with self.csf.open('ab') as stream:
            stream.write(b'x')
        with self.assertRaisesRegex(ValueError, 'Changed CSF table'):
            audit.read_run(cpu, 'fulvene', False)

    def test_malformed_and_stale(self):
        for i, (old, new) in enumerate([
            ('residual=1e-12', 'residual=1e-11'), ('iterations=16', 'iterations=101'),
            ('1e-11 -12', '1e-10 -12'), ('iterations=4', 'iterations=101'),
            ('-12 -10 -9', 'nan -10 -9'), ('threshold=1e-10', 'threshold=1e-8'),
            ('SCF iteration converged.', ''), ('STEP_RESULT 0', 'SKIP 0'),
            ('checked=1296', 'checked=1295'), ('CUDA DF-RHF device=0', ''), ('n=114 aux=', 'n=113 aux='),
        ]):
            folder = self.fixture(f'fulvene-gpu-{i+1}', old=old, new=new)
            with self.assertRaises(ValueError, msg=new):
                audit.read_run(folder, 'fulvene', True)
        stale = self.fixture('fulvene-cpu')
        (stale / 'input.json').write_text('{}')
        with self.assertRaises(ValueError):
            audit.read_run(stale, 'fulvene', False)

    def test_missing_run_and_eri_failure(self):
        self.fixture('fulvene-cpu')
        self.fixture('fulvene-gpu-2', old='failed=0', new='failed=1')
        result, _ = audit.case_report(self.root, 'fulvene', 1)
        self.assertFalse(result['accuracy_ok'])
        self.assertEqual(result['gpu_complete'], 1)
        self.assertEqual(result['invalid'], {'fulvene-gpu-1': 'missing'})
        self.assertEqual(result['checks']['eri']['failed'], 2)
        self.assertEqual(result['checks']['rhf']['failed'], 1)
        self.assertIn('积分张量超限', result['status'])

    def test_cross_check_does_not_replace_original(self):
        self.fixture('fulvene-cpu', old='-12 -10 -9', new='-12.00000001 -10 -9')
        self.fixture('fulvene-cpu-4')
        self.fixture('fulvene-gpu-1')
        report, rows = audit.case_report(self.root, 'fulvene', 1)
        self.assertFalse(report['accuracy_ok'])
        self.assertEqual(report['checks']['eri']['count'], 1)
        self.assertEqual(len(rows), 14)
        self.assertEqual(report['references']['fulvene-cpu']['states']['failed'], 1)
        self.assertEqual(report['references']['fulvene-cpu-4']['states']['failed'], 0)
        self.assertEqual(report['checks']['gaps']['failed'], 2)
        table = audit.table({'fulvene': report})
        self.assertIn('-12.000000000000', table)
        self.assertIn('0.000e+00 / 1.000e-08 / 1.000e-08<br>0.000e+00 / 0.000e+00 / 0.000e+00', table)
        self.assertIn('能量超限', table)
        self.assertNotIn('积分张量超限', table)

    def test_pinned_reference_requires_four_threads_and_keeps_eight(self):
        self.fixture('fulvene-cpu', threads=8, old='-12 -10 -9', new='-12.00000001 -10 -9')
        self.fixture('fulvene-gpu-1')
        profile = settings.CASES['fulvene']._replace(reference_threads=4, repeats=1)
        with patch.dict(settings.CASES, fulvene=profile):
            missing, _ = audit.case_report(self.root, 'fulvene', 1)
            self.assertFalse(missing['accuracy_ok'])
            self.assertEqual(missing['checks']['states']['missing'], 3)
            self.fixture('fulvene-cpu-4')
            report, rows = audit.case_report(self.root, 'fulvene', 1)
        self.assertTrue(report['performance_ready'])
        self.assertEqual(report['acceptance_references'], ['fulvene-cpu-4'])
        self.assertEqual(report['diagnostic_references'], ['fulvene-cpu'])
        self.assertEqual(report['checks']['states']['failed'], 0)
        self.assertEqual(report['references']['fulvene-cpu']['states']['failed'], 1)
        self.assertEqual(sum(r['failed'] for r in rows if r['role'] == 'diagnostic'), 3)
        self.assertIn('（诊断）', audit.table({'fulvene': report}))

    def test_append_without_overwriting(self):
        spec = settings.job('fulvene', True, self.root)
        first = self.fixture('fulvene-gpu-1')
        old = (first / 'run.log').read_bytes()
        with patch('subprocess.run') as call, patch('builtins.print'):
            call.return_value.returncode = 1
            self.assertFalse(run.launch(Path('/missing'), spec, self.root, 'fulvene', True,
                                        self.root / 'lock', {}, {}))
        self.assertEqual(old, (first / 'run.log').read_bytes())
        self.assertTrue((self.root / 'fulvene-gpu-2/exit.json').exists())


if __name__ == '__main__':
    unittest.main()
