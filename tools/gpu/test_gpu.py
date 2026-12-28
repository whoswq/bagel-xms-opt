"""Host-only regression tests for the GPU fixtures and acceptance rules."""
import importlib.util
import json
import math
import os
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from collections import Counter
from pathlib import Path

from benchmark import (PRECISIONS, REMOVED_OPTIONS, check_backend, check_energy, check_step_energy, gpu_options,
                       main as benchmark_main, matrix_checks, parse, scf_retries)
from inputs import make
from research.analyze import summarize
from research.casscf.short_probe import dispatch, solver, native_white, packed_active
from research.casscf.checks.check_hessian import generate as generate_hessian, verify as verify_hessian
from research.casscf.iteration import read_steps
from research.casscf.full_inputs import cases, inputs
from research.casscf.full_summary import checks, profile_fields, update_times
from research.casscf.oxazole_energy import fixture as energy_fixture
from research.casscf.oxazole import coverage, efn_input, force_probe, vector_checks
from research.casscf.summary import (active_integrals, compare_snapshots, compare_states, host_df_schedule,
                                     read_snapshot, step_rows, white_samples)
from research.trace_pipeline import analyze, casscf, merged, overlap


class BenchTests(unittest.TestCase):
    def test_compensated_reference_is_cpu_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            job = root/'input.json'
            job.write_text(json.dumps({'bagel': [{'title': 'molecule'}, {'title': 'hf'}]}))
            argv = ['benchmark.py', 'BAGEL', str(job), str(root), '--modes', 'dense',
                    '--compensated-cpu', '--cpu-repeat', '1', '--repeat', '3']
            calls = []

            def run(command, stdout, **kwargs):
                mol, hf = json.loads(command[1].read_text())['bagel']
                gpu = 'gpu' in mol
                self.assertNotIn('thresh', hf)
                calls.append(gpu)
                if gpu:
                    self.assertNotIn('compensated_df', hf)
                    self.assertEqual(mol['gpu']['precision'], 'fast')
                    stdout.write('GPU_REQUEST device=0 precision=fast\n'
                                 'GPU_FALLBACK stage=rhf reason=nonresident backend=native\n'
                                 'CUDA DF-RHF device=0\nCUDA df_storage=dense integrals=cuda\n')
                else:
                    self.assertIs(hf['compensated_df'], True)
                    stdout.write('CPU RHF compensated DF reference\n')
                stdout.write('RHF_RESULT energy=-100.0 residual=1e-14 iterations=12\n')
                return subprocess.CompletedProcess(command, 0)

            with patch.object(sys, 'argv', argv), patch('subprocess.run', run), patch('builtins.print'):
                self.assertEqual(benchmark_main(), 0)
                self.assertEqual(calls, [False, True, True, True])
                result = json.loads((root/'results.json').read_text())
                self.assertEqual(result['cpu_reference'], 'compensated_df')
                self.assertEqual(result['requested_precision'], 'fast')
                self.assertEqual(result['runs'][1]['precision'], 'fp64')
                self.assertEqual(result['failed'], 0)
            # A CPU executable ignoring the option must not become the reference.
            def unrecognized(command, stdout, **kwargs):
                stdout.write('RHF_RESULT energy=-100.0 residual=1e-14 iterations=12\n')
                return subprocess.CompletedProcess(command, 0)

            with patch.object(sys, 'argv', argv), patch('subprocess.run', unrecognized), patch('builtins.print'):
                self.assertEqual(benchmark_main(), 1)
                failure = json.loads((root/'results.json').read_text())
                self.assertEqual(failure['runs'][0]['reason'], 'unexpected CPU compensation mode')

    def test_f_shell_contractions(self):
        generator = Path(__file__).resolve().parents[2] / 'src/integral/cuda/tables.py'
        generated = subprocess.check_output([sys.executable, generator], text=True)
        self.assertIn('struct Roots<6>', generated)
        deriv = generated.split('#define DISPATCH_DERIVATIVE ')[1].splitlines()[0].split()
        self.assertEqual(len(deriv), 50)
        eri, core = generated.split('#define DISPATCH_ERI ')[1].split('#define DISPATCH_CORE ')
        for a in range(4):
            for b in range(a+1):
                self.assertIn(f'LAUNCH({a},{b})', core.split())
                for c in range(5):
                    self.assertIn(f'LAUNCH({a},{b},{c})', eri.split())
                    self.assertIn(f'LAUNCH({a},{b},{c})', deriv)
        for c in range(5):
            self.assertIn(f'LAUNCH(4,0,{c})', eri.split())

        # The widest tensor has 441 outputs per shell triple. Compile the
        # generated projection on a host to exercise both layouts without CUDA.
        start = generated.index('template<> struct Contract<3,3,4>')
        end = generated.index('template<> struct Contract<', start+1)
        code = """
#include <cmath>
#define __device__
#define __forceinline__ inline
template<int, int, int> struct Contract;
""" + generated[start:end] + """
struct Axis {
  double seed;
  double operator()(int a, int b, int c) const {
    return std::sin(seed + 11*a + 17*b + 23*c);
  }
};
int main() {
  using FFG = Contract<3,3,4>;
  double whole[7*7*9] = {};
  Axis x{0.2}, y{1.3}, z{0.4};
  FFG::add<false>(x, y, z, 0.5, whole, 0);
  for (int i = 0; i < 7; ++i) {
    double row[7*9] = {};
    FFG::add<true>(x, y, z, 0.5, row, i);
    for (int j = 0; j < 7; ++j)
      for (int k = 0; k < 9; ++k) {
        double v = whole[(j*7+i)*9+k];
        if (!std::isfinite(v) || v != row[j*9+k]) return 1;
      }
  }
  return 0;
}
"""
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / 'ffg'
            subprocess.run(['c++', '-std=c++11', '-x', 'c++', '-', '-o', binary],
                           input=code, text=True, check=True)
            subprocess.run([binary], check=True)

    def test_semicanonical_time(self):
        fields = profile_fields('    [CASOPT_PROF] macros=16 semi=0.070s | sigmas(dav=10,semi=8)')
        self.assertEqual(fields['semi'], '0.070')

    def test_oxazole_pair(self):
        cpu, gpu = efn_input(False), efn_input(True)
        self.assertEqual(cpu['bagel'][1]['grads'][1]['nacmtype'], 'full')
        opt = gpu['bagel'][1]['method'][0]['casscf_opt'].pop('gpu')
        self.assertTrue(opt['enabled'])
        self.assertEqual(opt['precision'], 'fast')
        self.assertFalse(REMOVED_OPTIONS.intersection(opt))
        self.assertEqual(cpu, gpu)
        source = force_probe()
        self.assertLess(source.index('const double start_e'), source.index('auto evaluate ='))
        self.assertLess(source.index('energyvec = force->energyvec()'), source.index('const double end_e'))
        self.assertLess(source.index('compute_batch(jobs)'), source.index('EFN_SECONDS'))
        self.assertLess(source.index('results.size() != jobs.size()'), source.index('EFN_VECTOR'))
        self.assertIn('results[j]->data()[i]', source)
        self.assertEqual(source.count('EFN_VECTOR'), 1)

    def test_oxazole_energy(self):
        replay, prod = energy_fixture('gpu'), energy_fixture('prod')
        self.assertEqual(replay[0], prod[0])
        self.assertEqual(replay[0]['title'], 'load_ref')
        self.assertEqual(prod[1]['title'], 'casscf')
        self.assertTrue(replay[1].pop('probe_initial'))
        opts = prod[1]['casscf_opt'].pop('gpu')
        self.assertTrue(opts.pop('enabled'))
        self.assertEqual(opts, replay[1].pop('probe_replay_gpu'))
        self.assertEqual(replay, prod)
        adaptive = energy_fixture('prod_adaptive')
        self.assertTrue(adaptive[1]['casscf_opt'].pop('adaptive_fci_thresh'))
        self.assertEqual(adaptive, energy_fixture('prod'))
        self.assertEqual(energy_fixture('prod_small')[1]['casscf_opt']['gpu']['memory_fraction'], .08)

    def test_atom_norms(self):
        zero = [0.]*24
        results = vector_checks(zero, [.8e-12, .8e-12, 0., .9e-12]+[0.]*20)
        self.assertEqual((results['failed'], results['abs_fallback']), (1, 1))
        self.assertEqual(results['worst_atom_1based'], 1)
        with self.assertRaises(ValueError):
            vector_checks(zero, [math.nan]*24)

    def test_coupled_steps_must_be_resident(self):
        log = """CUDA_CI rows=13860 states=8 solves=16 natural=16 rdm=17 denominator=15 transport=16 semi=1 mo=16 schur_calls=32 schur_images=2699
CUDA_CAS_RAW_HITS 16 projections=16 active=16
CUDA_CAS_HESSIAN steps=140 updates=15
CUDA_CAS_MICRO steps=110
CUDA_CI_TR steps=30 rotations=2760 resident=1
[CASOPT_PROF] semi_hit=1
"""
        self.assertEqual(coverage(log, 16, 140)['resident_aughess'], 110)
        for key in ('resident=1', 'solves=16', 'semi_hit=1'):
            with self.assertRaises(ValueError):
                coverage(log.replace(key, key.split('=')[0]+'=0'), 16, 140)

    def test_shared_start(self):
        electrons = dict(C=6, O=8, N=7, H=1)
        rows = list(cases())
        self.assertEqual(len(rows), 6)
        for name, mol, method, source in rows:
            with self.subTest(name=name):
                n = sum(electrons[a['atom']] for a in mol['geometry'])
                self.assertEqual(n-2*method['nclosed'], {
                    'fulvene': 6, 'oxazole': 12, 'nitromethane': 10, 'oxirane': 6,
                    'stilbene-dz': 10, 'stilbene-tz': 6}[name])
                pair = inputs(mol, method)
                self.assertEqual(pair['prepare'][1], dict(method, title='hf'))
                self.assertEqual(pair['cpu'][0], pair['gpu'][0])
                self.assertTrue(pair['cpu'][0]['continue_geom'])
                gpu = pair['gpu'][1].copy()
                self.assertEqual(gpu.pop('probe_replay_gpu')['device'], 0)
                self.assertEqual(gpu, pair['cpu'][1])
                self.assertTrue(gpu['probe_initial'])
                self.assertNotIn('conv_ignore', gpu)
                self.assertEqual(source.startswith('examples/'), name in ('fulvene', 'oxazole'))

    def test_full_energy_checks(self):
        states = [-230.0, -229.9, -229.8]
        check = checks(states, [states[0], states[1]+2e-11, states[2]+5e-13])
        self.assertEqual(check['states']['failed'], 0)
        self.assertEqual(check['gaps']['count'], 3)
        self.assertEqual(check['gaps']['failed'], 0)
        self.assertEqual(check['gaps']['abs_fallback'], 0)
        # Both total energies pass independently, but their errors add in the gap.
        opposite = checks([-537., -536.8], [-537.+8e-10, -536.8-8e-10])
        self.assertEqual(opposite['states']['failed'], 0)
        self.assertEqual(opposite['gaps']['failed'], 1)
        shifted = [x+2e-8 for x in states]
        self.assertEqual(checks(states, shifted, intermediate=True)['states']['failed'], 0)
        self.assertEqual(checks(states, shifted)['states']['failed'], 3)
        for bad in ([], states[1:], [*states[:2], math.nan]):
            with self.assertRaises(ValueError):
                checks(states, bad)

    def test_rejected_casscf_update(self):
        log = ('STEP_RESULT 0 -2 -1\nMACRO_WALL 0 0.25\n'
               '    * CASOPT trust-region rejected step (dE=1e-4)\nSTEP_RESULT 2 -3 -2\n')
        self.assertEqual(update_times(log, 3, 2)['rejected'], 1)
        for invalid in (log.replace('rejected', 'missing'), log.replace('WALL 0', 'WALL 1'),
                        log.replace('0.25', 'nan')):
            with self.assertRaises(ValueError):
                update_times(invalid, 3, 2)

    def test_host_df_schedule(self):
        row = '  CUDA_HOST_DF overlapped=4 tasks=7 wait_s=1e-6\n'
        self.assertIsNone(host_df_schedule('', False))
        self.assertEqual(host_df_schedule(row, True), dict(overlapped=4, tasks=7, wait_s=1e-6))
        for invalid in (row * 2, row.replace('=4', '=8'), row.replace('1e-6', 'nan'),
                        row.replace('1e-6', '-1'), row.split(' wait_s')[0]):
            with self.assertRaises(ValueError):
                host_df_schedule(invalid, True)
        with self.assertRaises(ValueError):
            host_df_schedule(row, False)

    def test_short_casscf(self):
        log = 'STEP_RESULT 0 -996.3 -996.1\nSTEP_RESULT 1 -996.4 -996.2\n'
        states = step_rows(log, 'STEP_RESULT', 2)
        for bad in [log + log, log.replace('-996.3', 'nan'), log.splitlines()[0]]:
            with self.assertRaises(ValueError):
                step_rows(bad, 'STEP_RESULT', 2)
        with self.assertRaises(ValueError):
            compare_states(states, states[:1])
        result = compare_states(states, [[-996.3, -996.1+3.e-11], [-996.4, -996.2+5.e-13]])
        self.assertEqual(result['states']['failed'], 0)
        self.assertEqual(result['gap']['failed'], 1)
        self.assertEqual(result['gap']['abs_fallback'], 0)
        near_zero = compare_states([[0., 0.]], [[0., 5.e-13]])
        self.assertEqual(near_zero['gap']['abs_fallback'], 1)
        self.assertEqual(merged([(5, 8), (1, 4), (2, 6), (12, 14)]), [(1, 8), (12, 14)])

    def test_iteration_times(self):
        log = ''.join(
            f'NATIVE_CSF_FCI_DONE roots=2 iterations=8 true_max_rms=1e-9 threshold=1e-8\n'
            f'STEP_RESULT {i} -996.3 -996.1\nSTEP_RMS {i} 0.0004 1e-9\n'
            f'res : 0.0001\nMACRO_WALL {i} {t}\n'
            for i, t in enumerate((5., 1., 2.)))
        log += '[CASOPT_PROF] macros=3 micros=3 micro=2.0s total=200.0s\n'
        self.assertEqual(read_steps(log)['warm_s'], 1.5)
        for bad in (log.replace('WALL 2', 'WALL 1'), log.replace('WALL 0 5.0', 'WALL 0 nan'),
                    log + 'CUDA_CAS_MICRO steps=1\n', log.replace('micros=3', 'micros=2')):
            with self.assertRaises(ValueError):
                read_steps(bad)

    def test_hessian_probe(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            generate_hessian(root)
            self.assertIn('resident_ah=false', (root/'solver.cc').read_text())
            self.assertIn('HVP_CHECK', (root/'src/casopt/df_projected.h').read_text())
        log = ('HVP_CHECK error=2e-13 scale=0.1 failed=0 abs_fallback=1\n'
               '[CASOPT_PROF] macros=1 micros=1 micro=1.0s\n')
        self.assertEqual(verify_hessian(log), dict(checks=1, max_error=2.e-13, failed=0, abs_fallback=1))
        with self.assertRaises(ValueError):
            verify_hessian(log.replace('micros=1', 'micros=2'))

    def test_probe_sources(self):
        self.assertIn('probe_cas', dispatch())
        self.assertIn('molecule.gpu.precision=fp64', dispatch())
        self.assertIn('STEP_RESULT', solver())
        self.assertIn('dump("orbital_gradient"', solver())
        self.assertIn('cas/micro', solver(True))
        self.assertIn('PROBE_WHITE FP64', native_white())
        self.assertIn('PROBE_ACTIVE packed', packed_active())

    def test_local_study_input(self):
        script = Path(__file__).resolve().parent / 'research/casscf/study_input.py'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root / 'cas8.bgcsf'
            table.write_bytes(b'table')
            seed = root / 'mo'
            seed.write_bytes(b'seed')
            data = dict(bagel=[dict(csf_table=table.name, abcd_mo=str(seed))])
            cmd = [sys.executable, '-B', script, '--copy-seed']
            output = subprocess.check_output(cmd, input=json.dumps(data), text=True, cwd=root,
                                             env={'BAGEL_CSF_TABLES': str(root)})
            self.assertEqual(json.loads(output)['bagel'][-1]['csf_table'], str(table))
            self.assertEqual((root/'seed.bin').read_bytes(), seed.read_bytes())

    def test_study_drivers(self):
        scripts = Path(__file__).resolve().parent / 'research/casscf'
        for file, args, marker in [
            ('abcd/generate.py', ['dispatch'], 'abcd::prepare(cur_geom,itree)'),
            ('abcd/generate.py', ['solver'], 'ABCD_MACRO'),
            ('sa3/seeds/dispatch.py', [], 'common_df'),
            ('sa3/seeds/dispatch.py', ['--cpu'], 'CPU control only'),
            ('sa3/gpu/solver.py', [], 'ABCD_MACRO'),
            ('stability/export.py', [], 'L.bin'),
        ]:
            with self.subTest(driver=file, args=args):
                source = subprocess.check_output([sys.executable, '-B', scripts/file, *args], text=True)
                self.assertIn(marker, source)

    def test_casscf_replay_sources(self):
        scripts = Path(__file__).resolve().parent / 'research/casscf/checks'
        capture = subprocess.check_output([sys.executable, '-B', scripts/'capture.py'], text=True)
        self.assertIn('ofstream out("trial.bin"', capture)
        self.assertIn('resident_ah=false', capture)
        replay = subprocess.check_output([sys.executable, '-B', scripts/'replay.py'], text=True)
        self.assertIn('static cudaEvent_t stages', replay)
        self.assertIn('stamp(5);', replay)
        self.assertIn('fock-reference', replay)

    def test_short_report_cli(self):
        # The state energies can pass even when the independently checked gap fails.
        script = Path(__file__).parent/'research'/'casscf'/'summary.py'
        log = """CUDA DF-RHF device=0
RHF_RESULT energy=-100 residual=1e-13 iterations=4
PackedWhitenedDF built
NATIVE_CSF_FCI_DONE roots=2 iterations=4 true_max_rms=5e-9 threshold=1e-8
STEP_RESULT 0 -100 -99.9
STEP_RMS 0 3e-4 5e-9
res : 1.0e-4
Convergence not reached!
[CASOPT_PROF] macros=1 micros=1 setup=0.1s total=1.2s | sigmas(dav=2,audit=2)
METHOD: MOLECULE 0.1
METHOD: HF 0.2
METHOD: CASSCF 1.2
"""
        with tempfile.TemporaryDirectory() as folder:
            dirs = [Path(folder)/k for k in ('reference', 'candidate')]
            for d in dirs:
                d.mkdir()
                (d/'run.log').write_text(log)
                (d/'input.json').write_text(json.dumps(dict(bagel=[dict(gpu={}), dict(thresh=1e-12),
                    dict(maxiter=1, conv_ignore=True, nstate=2, probe_cas='cpu')])))
                (d/'time.json').write_text(json.dumps(dict(exit_code=0, wall_seconds=2, peak_MiB=128)))
            cmd = [sys.executable, '-B', script, '--short', *dirs]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            config = dirs[0]/'input.json'
            reference = json.loads(config.read_text())
            reference['bagel'][0]['gpu']['overlap_cas_df'] = False
            config.write_text(json.dumps(reference))
            (dirs[1]/'run.log').write_text('CUDA_HOST_DF overlapped=7 tasks=7 wait_s=0\n' + log)
            result = subprocess.run(cmd, capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout)['runs']['candidate']['host_df_schedule']['tasks'], 7)
            (dirs[1]/'run.log').write_text(log.replace('-99.9', '-99.90000000002'))
            result = subprocess.run(cmd, capture_output=True)
            self.assertEqual(result.returncode, 1)
            errors = json.loads(result.stdout)['runs']['candidate']['vs_first']
            self.assertEqual((errors['states']['failed'], errors['gap']['failed']), (0, 1))

    def test_white_samples(self):
        rows = [f'PROBE_DF_SAMPLE {j} {j} 5e-13 0.1\n' for j in range(24)]
        rows[0] = 'PROBE_DF_SAMPLE 0 0 1.1e-12 0.5\n'
        results = white_samples(''.join(rows))
        self.assertEqual((results['failed'], results['abs_fallback']), (1, 23))
        with self.assertRaises(ValueError):
            white_samples(''.join(rows[1:]+rows[-1:]))

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'NumPy needed for optional matrix snapshots')
    def test_casscf_snapshots(self):
        import numpy as np
        names = ('coeff core_energy core_fock mo1e mo2e rdm1 rdm2 natural L_AA '
                 'active_fock qxr orbital_gradient denom step updated_coeff').split()
        def snapshot(changes):
            return b''.join(f'{key} 4\n'.encode() + struct.pack('dddd', *changes.get(key, (0., 0.)), 0., 0.)
                            for key in names)
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder)/'a', Path(folder)/'b'
            a.write_bytes(snapshot({}))
            b.write_bytes(snapshot({'rdm1': (8.e-13, 8.e-13), 'mo2e': (3.e-13, 4.e-13)}))
            result = compare_snapshots(read_snapshot(a), read_snapshot(b), 0)
            self.assertEqual((result['failed'], result['abs_fallback']), (1, 1))
            self.assertEqual(result['objects']['rdm1']['failed'], 1)
            for invalid in [snapshot({})[:-1], snapshot({})+b'?', snapshot({'step': (math.nan, 0.)})]:
                b.write_bytes(invalid)
                with self.assertRaises((ValueError, EOFError)):
                    read_snapshot(b)

        # Two active orbitals, one closed and one virtual. One natural orbital changes sign.
        ref = dict(natural=np.eye(2).ravel(), coeff=np.eye(4).ravel(), updated_coeff=np.eye(4).ravel(),
                   L_AA=np.array([1.,2.,2.,3.]), mo2e=np.outer([1.,2.,3.], [1.,2.,3.]).ravel(),
                   qxr=np.ones(8), step=np.ones(5), orbital_gradient=np.ones(5))
        other = dict(ref, natural=np.array([-1.,0.,0.,1.]), updated_coeff=np.diag([1.,-1.,1.,1.]).ravel(),
                     L_AA=np.array([1.,-2.,-2.,3.]), qxr=np.array([-1.,1.,-1.,-1.,1.,-1.,1.,1.]),
                     step=np.array([-1.,1.,-1.,1.,1.]), orbital_gradient=np.array([-1.,1.,-1.,1.,1.]))
        self.assertEqual(active_integrals(other)['failed'], 0)
        result = compare_snapshots(ref, other, 1)
        self.assertEqual((result['phase_flips'], result['failed']), (1, 0))

    def test_casscf_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.sqlite'
            with sqlite3.connect(path) as db:
                db.executescript("""
                    CREATE TABLE StringIds(id, value);
                    INSERT INTO StringIds VALUES (1,'void a::multiply<1>()'),(2,'b::multiply()');
                    CREATE TABLE NVTX_EVENTS(text,start,end);
                    INSERT INTO NVTX_EVENTS VALUES ('cas/solve',0,12000000),('cas/micro',2000000,9000000);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,demangledName);
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,5000000,1),(4000000,6000000,2);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,copyKind,bytes);
                    INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                        (1000000,5000000,1,4),(4000000,8000000,2,8),(6000000,7000000,8,16);
                """)
            db.close()
            row = casscf(path)['micro']
            self.assertEqual(row['top_kernel_union_ms'], {'a::multiply': 3., 'b::multiply': 2.})
            self.assertEqual((row['kernel_union_ms'], row['host_copy_union_ms'], row['overlap_ms']), (4, 6, 4))
            self.assertEqual((row['h2d_bytes'], row['d2h_bytes'], row['d2d_bytes']), (0, 8, 16))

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

    def test_geometries(self):
        for n in (1, 2, 4):
            mol = make(n)
            self.assertEqual(mol, make(n))
            self.assertEqual(Counter(a['atom'] for a in mol['geometry']),
                             {'C': 26*n, 'H': 20*n})
            self.assertEqual(mol['df_basis'], 'aug-cc-pvdz-jkfit')

    def test_energy_gate(self):
        self.assertEqual(check_energy(0., 1.e-9), dict(error=1.e-9, abs_fallback=0, failed=0))
        self.assertEqual(check_energy(0., -math.nextafter(1.e-9, math.inf))['failed'], 1)
        self.assertEqual(check_energy(-100., -100.+9.e-10)['failed'], 0)
        self.assertEqual(check_energy(-100., -100.+1.01e-9)['failed'], 1)
        self.assertEqual(check_energy(-537., -537.+4.e-10)['failed'], 0)
        self.assertEqual(check_energy(-537., -537.+4.e-9)['failed'], 1)
        self.assertEqual(check_step_energy(0., 1.e-11), dict(error=1.e-11, abs_fallback=1, failed=0))
        self.assertEqual(check_step_energy(0., math.nextafter(1.e-11, math.inf))['failed'], 1)
        for val in (math.nan, math.inf):
            self.assertEqual(check_energy(-1., val)['failed'], 1)

    def test_precision_selection(self):
        fixture = dict(device=2, memory_fraction=.9, overlap_cas_df=False, reuse_cas_df=True)
        self.assertEqual(PRECISIONS, ('fast', 'accurate', 'fp64'))
        self.assertEqual(gpu_options(fixture, 'resident', False)['precision'], 'fast')
        for precision in PRECISIONS:
            opt = gpu_options(fixture, 'resident', False, precision)
            self.assertEqual(opt['precision'], precision)
            self.assertEqual(gpu_options(opt, 'resident', False), opt)
            self.assertTrue(fixture.items() <= opt.items())
            self.assertFalse(REMOVED_OPTIONS.intersection(opt))
        for mode in ('fp64', 'ozaki2', 'resident-fp64'):
            with self.assertRaises(ValueError):
                gpu_options(fixture, mode, False)
        for key in REMOVED_OPTIONS:
            with self.assertRaisesRegex(ValueError, key):
                gpu_options({key: False}, 'resident', False)
        with self.assertRaises(ValueError):
            gpu_options(fixture, 'resident', False, 'typo')
        with self.assertRaises(ValueError):
            gpu_options(fixture, 'resident', True)

    def test_fixture_profiles(self):
        script = Path(__file__).with_name('inputs.py')
        baseline = None
        with tempfile.TemporaryDirectory() as folder:
            for precision in PRECISIONS:
                root = Path(folder) / precision
                subprocess.run([sys.executable, script, root, '--precision', precision], check=True)
                cases = {}
                for path in root.glob('*.json'):
                    blocks = json.loads(path.read_text())['bagel']
                    if 'gpu' in blocks[0]:
                        opt = blocks[0]['gpu']
                        self.assertEqual(opt.pop('precision'), precision)
                        self.assertFalse(REMOVED_OPTIONS.intersection(opt))
                    for stage in blocks[1:]:
                        self.assertNotIn('precision', stage.get('casscf_opt', {}).get('gpu', {}))
                    cases[path.name] = blocks
                if baseline is not None:
                    self.assertEqual(cases, baseline)
                baseline = cases

    def test_resident_native_fp64(self):
        opt = gpu_options({}, 'resident', False, 'fp64')
        self.assertTrue(opt['pipeline'] and opt['resident_scf'] and opt['integrals'])
        log = ('GPU_REQUEST device=0 precision=fp64\n'
               'CUDA_RESIDENT_SCF n=41 orbital_moduli=0\n'
               'CUDA_METRIC source=cuda method=fp64 moduli=0 n=116\n'
               'CUDA_NATIVE_DF whitening=dgemm coulomb=dgemv half=dgemm exchange=dsyrk\n'
               'CUDA_PIPELINE pairs=861 resident=116 registered=0 spill_bytes=0\n'
               'CUDA_SCF_PHASE iteration_moduli=0 orbital_moduli=0\n'
               'CUDA_SCF_PRECISION fast_evaluations=0 final_evaluations=18 final_moduli=0 orbital_moduli=0\n'
               'CUDA_SCF_TRANSFERS iteration_h2d=0 iteration_d2h=628\n'
               'RHF_RESULT energy=-76 residual=9e-13 iterations=18')
        self.assertEqual(check_backend(log, opt)['resident_aux'], 116)
        for invalid in (log.replace('orbital_moduli=0', 'orbital_moduli=18'),
                        log.replace('source=cuda', 'source=cpu'),
                        log.replace('half=dgemm', 'half=int8'),
                        log.replace('final_moduli=0', 'final_moduli=18'),
                        log.replace('iteration_moduli=0', 'iteration_moduli=14'),
                        log + '\nCUDA Ozaki II GEMMul8 3.5.7'):
            with self.assertRaises(ValueError):
                check_backend(invalid, opt)

    def test_spectral_metric(self):
        opt = gpu_options({}, 'resident', False, 'accurate')
        log = ('GPU_REQUEST device=0 precision=accurate\n'
               'CUDA Ozaki II GEMMul8 3.5.7 moduli=20/20/20\n'
               'CUDA_RESIDENT_SCF n=41 orbital_moduli=0\n'
               'CUDA_PIPELINE pairs=9 resident=116 registered=0 spill_bytes=0\n'
               'CUDA_METRIC source=cuda method=spectral moduli=20 n=32\n'
               'CUDA_SPECTRAL correction_moduli=20 steps=1 initial=1e-9 final=7e-15 whitening_moduli=20\n'
               'CUDA_SCF_PHASE iteration_moduli=18 orbital_moduli=0\n'
               'CUDA_SCF_PRECISION fast_evaluations=0 final_evaluations=18 final_moduli=18 orbital_moduli=0\n'
               'CUDA_SCF_TRANSFERS iteration_h2d=0 iteration_d2h=628\n'
               'RHF_RESULT energy=-76 residual=9e-13 iterations=18')
        check_backend(log, opt)
        self.assertEqual(scf_retries(log), 0)
        chol = log.replace('method=spectral', 'method=cholesky removed=0 cutoff=1e-8').replace(
            'CUDA_SPECTRAL', 'CUDA_CHOLESKY rank=32 lower_bound=2e-7 margin=1e-11')
        check_backend(chol, opt)
        check_backend(log + '\nCUDA_CHOLESKY_FALLBACK reason=rank', opt)
        for bad in (chol.replace('rank=32', 'rank=30'), chol.replace('2e-7', '1e-8'),
                    chol.replace('2e-7', 'nan'), chol.replace('7e-15', '2e-12'),
                    chol + '\nCUDA_CHOLESKY_FALLBACK reason=rank'):
            with self.assertRaises(ValueError):
                check_backend(bad, opt)
        with self.assertRaises(ValueError):
            check_backend(chol, dict(opt, whitening='spectral'))
        for bad in ('7e-12', 'nan', 'inf', '-1', '1.00001e-12'):
            with self.assertRaises(ValueError):
                check_backend(log.replace('7e-15', bad), opt)
        for before, after in [('source=cuda', 'source=cpu'), ('20/20/20', '20/14/14'),
                              ('whitening_moduli=20', 'whitening_moduli=18'),
                              ('iteration_moduli=18', 'iteration_moduli=14'),
                              ('precision=accurate', 'precision=fast')]:
            with self.assertRaises(ValueError):
                check_backend(log.replace(before, after), opt)

    def test_rhf_backend_selection(self):
        fixture = dict(pipeline=True, resident_scf=True)
        for mode in ('dense', 'packed', 'stream', 'direct', 'auto', 'jk'):
            opt = gpu_options(fixture, mode, True)
            self.assertFalse(opt['pipeline'])
            self.assertNotIn('resident_scf', opt)
            self.assertEqual(opt['integrals'], mode != 'jk')
        log = ('GPU_REQUEST device=0 precision=fast\n'
               'GPU_FALLBACK stage=rhf reason=nonresident backend=native\n'
               '  CUDA df_storage=packed integrals=cuda\n')
        check_backend(log, gpu_options({}, 'packed', True))
        check_backend(log, gpu_options({}, 'auto', False))
        for mode in ('stream', 'jk', 'resident', 'pipeline'):
            with self.assertRaises(ValueError):
                check_backend(log, gpu_options({}, mode, False))
        for invalid in ('', log * 2, log.replace('packed', 'typo')):
            with self.assertRaises(ValueError):
                check_backend(invalid, gpu_options({}, 'auto', False))

    def test_casscf_device_planner(self):
        root = Path(__file__).resolve().parents[2]
        source = root / 'tools/gpu/research/casscf/checks/check_plan.cc'
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / 'check_plan'
            subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-pedantic', '-I', root,
                            source, '-o', binary], check=True)
            subprocess.run([binary], check=True)

    def test_casscf_gpu_options(self):
        root = Path(__file__).resolve().parents[2]
        source = root / 'tools/gpu/research/casscf/checks/check_options.cc'
        env = dict(os.environ, BAGEL_CAS_H='implicit', BAGEL_CUDA_SIGMA_CSR='legacy',
                   BAGEL_CUDA_SIGMA_GEMM='tiled', BAGEL_CAS_DAVIDSON='0',
                   BAGEL_CAS_GRAM='0', BAGEL_CAS_SCHUR_FAST='0',
                   BAGEL_CAS_SCHUR_RHS='0', BAGEL_CAS_SPMM='2')
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / 'check_options'
            for flags in ([], ['-DBAGEL_CI_DIAGNOSTICS']):
                with self.subTest(flags=flags):
                    subprocess.run(['c++', '-std=c++14', '-Wall', '-Wextra', '-pedantic', *flags,
                                    '-I', root, source, '-o', binary], check=True)
                    subprocess.run([binary], env=env, check=True)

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
            self.assertTrue(opt['resident_scf'] and opt['pipeline'])
            self.assertEqual(opt['precision'], 'fast')
            self.assertEqual(gpu_options(opt, 'resident', False), opt)
            self.assertFalse(gpu_options(opt, 'pipeline', False)['resident_scf'])
            self.assertNotIn('resident_scf', gpu_options(opt, 'dense', True))
            with self.assertRaises(ValueError):
                gpu_options(opt, 'resident', True)
        log = ('GPU_REQUEST device=0 precision=fast\n'
               'CUDA Ozaki II GEMMul8 3.5.7 moduli=20/20/20\n'
               'CUDA_RESIDENT_SCF n=840 orbital_moduli=20\n'
               'CUDA_METRIC source=cuda method=spectral moduli=20 n=32\n'
               'CUDA_SPECTRAL correction_moduli=20 steps=1 initial=1e-9 final=7e-15 whitening_moduli=20\n'
               'CUDA_PIPELINE pairs=861 resident=150 registered=0 spill_bytes=0\n'
               'CUDA_SCF_PHASE iteration_moduli=14 orbital_moduli=14\n'
               'CUDA_SCF_PHASE iteration_moduli=18 orbital_moduli=18\n'
               'CUDA_SCF_PRECISION fast_evaluations=12 final_evaluations=7 final_moduli=18 orbital_moduli=18\n'
               'CUDA_SCF_TRANSFERS iteration_h2d=0 iteration_d2h=628\n'
               'RHF_RESULT energy=-76 residual=9e-13 iterations=18')
        self.assertEqual(check_backend(log, opt)['resident_aux'], 150)
        self.assertEqual(scf_retries(log), 1)
        stream = gpu_options(opt, 'resident-stream', False)
        spilled = log.replace('resident=150', 'resident=0').replace('bytes=0', 'bytes=40').replace('h2d=0', 'h2d=760')
        self.assertEqual(check_backend(spilled, stream)['iteration_h2d'], 760)
        for invalid in (log.replace('CUDA_RESIDENT_SCF', ''), log.replace('h2d=0', 'h2d=1'),
                        log.replace('d2h=628', 'd2h=242064'), spilled.replace('h2d=760', 'h2d=720'),
                        log.replace('final_evaluations=7', 'final_evaluations=6'),
                        log.replace('final_moduli=18', 'final_moduli=14'),
                        log.replace('iteration_moduli=14', 'iteration_moduli=18')):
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
            self.assertTrue(opt['pipeline'] and opt['integrals'])
            self.assertFalse(opt['resident_scf'])
            for mode in ('auto', 'dense', 'jk'):
                self.assertFalse(gpu_options(opt, mode, False)['pipeline'])
            with self.assertRaises(ValueError):
                gpu_options(opt, 'pipeline', True)

    def test_tpe_casscf(self):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, Path(__file__).with_name('inputs.py'), folder], check=True)
            path = Path(folder)
            blocks = json.loads((path/'tpe1-casscf.json').read_text())['bagel']
            self.assertEqual(blocks[:2], json.loads((path/'tpe1-resident.json').read_text())['bagel'])
            cas = blocks[2]
            self.assertEqual((cas['nstate'], cas['nspin'], cas['nact']), (2, 0, 8))
            self.assertEqual(176-2*cas['nclosed'], 8)
            self.assertEqual(len(set(cas['active'])), 8)
            self.assertEqual(sum(i <= 88 for i in cas['active']), 4)
            self.assertTrue(cas['casscf_opt']['enabled'])
            short = json.loads((path/'tpe1-casscf-iter.json').read_text())['bagel']
            self.assertEqual(short[0]['gpu'].pop('memory_fraction'), .95)
            self.assertEqual(short[:2], blocks[:2])
            self.assertEqual(short[2], dict(cas, maxiter=3, conv_ignore=True, maxiter_fci=100))

    def test_tpe_atomic_start_controls(self):
        here = Path(__file__).resolve().parent
        saved = here / 'research/casscf/sa3/gpu'
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, here/'inputs.py', folder, '--precision', 'accurate'], check=True)
            for n, tag in [(8, 'full'), (10, 'expanded')]:
                reference = json.loads((saved/tag/'input.json').read_text())
                gpu = reference['bagel'][0]['gpu']
                for option in REMOVED_OPTIONS:
                    gpu.pop(option, None)
                gpu.update(precision='accurate', resident_scf=True)
                cas = reference['bagel'][-1]
                cas['csf_table'] = Path(cas['csf_table']).name
                for states in (2, 3):
                    cas['nstate'] = states
                    path = Path(folder) / f'tpe1-sa{states}-cas{n}.json'
                    self.assertEqual(json.loads(path.read_text()), reference)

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
            row = summarize(path, -100.+4.e-9, rtol=1.e-10)
            self.assertEqual(row['relative_diagnostic']['failed'], 0)
            self.assertEqual(row['failed'], 1)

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
        self.assertEqual(parse(header+step+result, True, True)['checks'], 3)
        with self.assertRaises(ValueError):
            parse(header+step.replace('GPU_CHECK K','other K')+result, True, True)


if __name__ == '__main__':
    unittest.main()
