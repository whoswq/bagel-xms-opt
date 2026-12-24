from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools.gpu.bench.__main__ import main
from tools.gpu.bench.prepare import job
from tools.gpu.bench.report import (parse, audit, summarize, dispatch_errors, precision_errors, gpu_differences,
                                    audit_input, report, _backends, _backend_errors)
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
    def test_orbital_probe_and_hits(self):
        probe = 'CUDA_CAS_ORBITAL cols=40 mismatch=0 selected=direct mods=14 phase=iteration\n'
        hits = 'CUDA_CAS_ORBITAL_HITS 3 mods14=3 mods18=0\n'
        def errors(text, fp64=False):
            return list(dispatch_errors(observe(text, [])['coverage'], True, fp64))
        self.assertFalse(errors(probe + hits))
        self.assertTrue(errors(probe + hits, True))
        self.assertTrue(errors(probe.replace('mismatch=0', 'mismatch=1') + hits))
        fallback = probe.replace('mismatch=0 selected=direct', 'mismatch=1 selected=library')
        self.assertFalse(errors(fallback))
        self.assertTrue(errors(fallback + hits))
        for bad in ('mods14=2 mods18=0', 'mods14=-1 mods18=4', 'mods14=3', 'mods14=0 mods18=3'):
            self.assertTrue(errors(probe + hits.replace('mods14=3 mods18=0', bad)))
        self.assertFalse(errors('CUDA_CAS_ORBITAL mismatch=0 selected=direct\nCUDA_CAS_ORBITAL_HITS 3'))

    def test_z_pair_arithmetic(self):
        log = """CAS_RESPONSE_Z_PAIRS backend=fp64 moduli=0 int8_calls=0 probes=1
CAS_RESPONSE_Z_PAIRS backend=ozaki moduli=18 int8_calls=8 fp64_calls=1 reuse=7
CAS_RESPONSE_Z threshold=1e-10 maxiter=400
"""
        row = observe(log, ['gradient', 'nac'])
        scope = row['coverage']
        self.assertEqual(len(row['effective_thresholds']['CAS_RESPONSE_Z']), 1)
        self.assertEqual(scope['CAS_RESPONSE_Z_PAIRS'][1]['int8_calls'], 8)
        self.assertFalse(list(dispatch_errors(scope, True, False)))
        self.assertEqual(list(dispatch_errors(scope, True, True)), ['Unexpected low-precision arithmetic'])
        scope['CAS_RESPONSE_Z_PAIRS'].pop()
        self.assertFalse(list(dispatch_errors(scope, True, True)))

    def test_precision_profiles(self):
        log = """GPU_REQUEST device=0 precision=fast
CUDA Ozaki II GEMMul8 3.5.7 moduli=0/20/20
CUDA_METRIC moduli=20
CUDA_RESIDENT_SCF orbital_moduli=20
CUDA_SCF_PHASE iteration_moduli=14 orbital_moduli=0
CUDA_SCF_PHASE iteration_moduli=18 orbital_moduli=0
CUDA_SCF_PRECISION fast_evaluations=8 final_evaluations=2 final_moduli=18 orbital_moduli=0
CUDA_CAS_OPTIONS precision=fast preconditioner=adaptive
CUDA_CASSCF OzakiII-20 trial_moduli=20
CUDA_CAS_PHASE setup_moduli=20 iteration_moduli=14 trial_moduli=14
CUDA_CAS_USAGE phase=setup mods=20 ozaki_half=0 ozaki_dense=0
CUDA_CAS_USAGE phase=iteration mods=14 ozaki_half=1 ozaki_dense=1
CUDA_CAS_USAGE phase=correction mods=18 ozaki_half=0 ozaki_dense=1
CUDA_CAS_USAGE phase=pt2 mods=20 ozaki_half=0 ozaki_dense=0
CUDA_CAS_ORBITAL phase=iteration mods=14 selected=direct mismatch=0
CUDA_CAS_HALF phase=setup k=22 mods=20
CUDA_CAS_HALF phase=iteration k=22 mods=14
CUDA_CAS_GEMM phase=iteration trans=0 selected=ozaki14
CUDA_CAS_GEMM phase=correction trans=0 selected=ozaki18
CUDA_CAS_GEMM phase=pt2 trans=0 selected=ozaki20
CUDA_CAS_PROJECT mods=14 selected=imma mma_mismatch=0
CUDA_CAS_PROJECT_HITS 35
CASPT2_GPU_REQUEST moduli=20 iteration_moduli=14
CASPT2_GPU_FOCK source=casscf
CASPT2_GPU_K2EXT_PLAN backend=fp64 moduli=0
CASPT2_GPU_RESIDUAL state=0 steps=10 reason=none
CASPT2_GPU_ITERATION state=0 requested=14 moduli=14 int8_calls=2 fp64_calls=0 fp32_steps=8 correction_moduli=18 correction_int8=1 correction_fp64=0
CASPT2_GPU_RESIDUAL state=1 steps=8 phase=lambda reason=memory
CASPT2_GPU_ITERATION state=1 requested=14 moduli=0 int8_calls=0 fp64_calls=0 fp32_steps=0 correction_moduli=0 correction_int8=0 correction_fp64=0
CAS_RESPONSE_Z_PAIRS backend=ozaki moduli=20 requested=20 int8_calls=8
CAS_RESPONSE_Y tasks=3 targets=2 requested=20 int8_calls=4 fp64_calls=2 probes=2
CAS_RESPONSE_CI expanded=16 requested=20 int8_calls=8 fp64_calls=8 probes=1
"""
        def errors(text, mode='fast'):
            scope = observe(text, [])['coverage']
            return list(precision_errors(scope, mode, 'xms-caspt2')) + list(dispatch_errors(scope, True, False))
        self.assertFalse(errors(log))
        self.assertTrue(errors(log, 'accurate'))
        self.assertTrue(errors(log.replace('targets=2 requested=20', 'targets=2 requested=14')))
        self.assertTrue(errors(log.replace('expanded=16 requested=20', 'expanded=16 requested=14')))
        self.assertFalse(errors(log.replace('expanded=16 requested=20', 'expanded=16 shared=0 requested=14')))
        self.assertTrue(errors(log.replace('expanded=16 requested=20', 'expanded=16 shared=1 requested=20')))
        self.assertFalse(errors(log+'CASPT2_GPU_COST requested=14 probes=1 int8_calls=8'))
        self.assertFalse(errors(log+'CASPT2_GPU_COST requested=0 probes=0 int8_calls=0'))
        self.assertTrue(errors(log+'CASPT2_GPU_COST requested=0 probes=1 int8_calls=0'))
        self.assertEqual(observe(log, [])['coverage']['CUDA_CAS_PROJECT_HITS'][0]['total'], 35)
        for old, new in (('precision=fast', 'precision=accurate'), ('20/20', '18/20'),
                         ('final_evaluations=2', 'final_evaluations=0'), ('final_moduli=18', 'final_moduli=14'),
                         ('orbital_moduli=20', 'orbital_moduli=18'), ('ozaki_half=1', 'ozaki_half=missing'),
                         ('ozaki_dense=1', 'ozaki_dense=-1'), ('int8_calls=0', 'int8_calls=2'),
                         ('requested=14', 'requested=18'), ('requested=20', 'requested=14'),
                         ('correction_moduli=18', 'correction_moduli=14'), ('reason=memory', 'reason=none'),
                         ('correction_int8=0', 'correction_int8=2'), ('fp32_steps=8', 'fp32_steps=-1'),
                         ('selected=imma', 'selected=library'), ('PROJECT_HITS 35', 'PROJECT_HITS -1'),
                         ('trial_moduli=20', 'trial_moduli=14'), ('trial_moduli=14', 'trial_moduli=20'),
                         ('ozaki18', 'ozaki14'), ('phase=pt2 mods=20', 'phase=pt2 mods=14'),
                         ('phase=iteration mods=14', 'phase=iteration mods=18'), ('mma_mismatch=0', 'mma_mismatch=1')):
            with self.subTest(old=old, new=new):
                self.assertTrue(errors(log.replace(old, new)))
        for tag in ('GPU_REQUEST', 'CUDA Ozaki II', 'CUDA_SCF_PHASE', 'CUDA_SCF_PRECISION', 'CUDA_CAS_PHASE',
                    'preconditioner', 'CUDA_CAS_OPTIONS', 'fp64_calls',
                    'CUDA_CAS_USAGE', 'phase=correction', 'phase=pt2', 'CASPT2_GPU_REQUEST', 'CASPT2_GPU_ITERATION'):
            with self.subTest(missing=tag):
                self.assertTrue(errors(log.replace(tag, 'missing')))
        accurate = '\n'.join(line for line in log.splitlines() if
                             'phase=correction' not in line and 'CUDA_SCF_PHASE iteration_moduli=14' not in line)
        accurate = accurate.replace('precision=fast', 'precision=accurate').replace('14', '18')
        accurate = accurate.replace('preconditioner=adaptive', 'preconditioner=fp64')
        accurate = accurate.replace('fast_evaluations=8', 'fast_evaluations=0')
        accurate = accurate.replace('fp32_steps=8', 'fp32_steps=0').replace('correction_int8=1', 'correction_int8=0')
        accurate = accurate.replace('correction_moduli=18', 'correction_moduli=0')
        self.assertFalse(errors(accurate, 'accurate'))
        self.assertTrue(errors(accurate.replace('requested=18', 'requested=14'), 'accurate'))
        self.assertTrue(errors(accurate.replace('fp32_steps=0', 'fp32_steps=8'), 'accurate'))
        self.assertTrue(errors(accurate+'\nCUDA_CI_PRECISION dav_trials=1', 'accurate'))

    def test_native_precision(self):
        log = """GPU_REQUEST device=0 precision=fp64
CUDA_RESIDENT_SCF orbital_moduli=0
CUDA_SCF_PHASE iteration_moduli=0 orbital_moduli=0
CUDA_SCF_PRECISION fast_evaluations=0 final_evaluations=14 final_moduli=0 orbital_moduli=0
CUDA_CAS_OPTIONS precision=fp64 preconditioner=fp64
CUDA_CASSCF FP64
CASPT2_GPU_REQUEST moduli=0 ozaki=0
CASPT2_GPU_K2EXT_PLAN backend=fp64 moduli=0
CAS_RESPONSE_Z_PAIRS backend=fp64 moduli=0 requested=0 int8_calls=0
"""
        scope = observe(log, [])['coverage']
        self.assertFalse(list(precision_errors(scope, 'fp64', 'xms-caspt2')))
        self.assertFalse(list(dispatch_errors(scope, True, True)))
        for extra in ('CAS_RESPONSE_Y requested=0 int8_calls=1', 'CAS_RESPONSE_CI requested=0 probes=1',
                      'CASPT2_GPU_COST requested=0 probes=1',
                      'CAS_RESPONSE_CI requested=0 int8_calls=1', 'CUDA_CI_TR fp32_seed=1',
                      'CAS_RESPONSE_CI requested=0 int8_calls=0 slab_int8=1',
                      'CAS_RESPONSE_Z_PAIRS backend=fp64 requested=0 moduli=0 probes=1',
                      'CASPT2_GPU_OZAKI backend=fp64 calls=1 reason=verification',
                      'CUDA_CAS_HALF selected=ozaki mods=20', 'CUDA_CAS_GEMM selected=ozaki14',
                      'CUDA_SPECTRAL correction_moduli=20', 'CUDA_CASSCF OzakiII-20 trial_moduli=20',
                      'CASPT2_GPU_REQUEST moduli=0 ozaki=0'):
            with self.subTest(extra=extra):
                leak = observe(log+extra, [])['coverage']
                self.assertTrue(list(precision_errors(leak, 'fp64', 'xms-caspt2')))
        leak = observe(log+'CASPT2_GPU_ITERATION state=1 fp32_steps=1', [])['coverage']
        self.assertTrue(list(precision_errors(leak, 'fp64', 'xms-caspt2')))
        for field in ('orbital_moduli', 'iteration_moduli', 'final_moduli', 'fast_evaluations'):
            bad = observe(log.replace(field+'=0', field+'=14'), [])['coverage']
            self.assertTrue(list(precision_errors(bad, 'fp64', 'xms-caspt2')))
        fallback = """GPU_REQUEST device=0 precision=fast
GPU_FALLBACK stage=rhf reason=pipeline_unavailable backend=native
CUDA_CAS_OPTIONS precision=fast preconditioner=adaptive
CUDA_CASSCF FP64
"""
        self.assertFalse(list(precision_errors(observe(fallback, [])['coverage'], 'fast', 'casscf')))

    def test_native_fallback_and_record_integrity(self):
        for mode, iteration in (('fast', 14), ('accurate', 18)):
            log = (f'GPU_REQUEST device=0 precision={mode}\n'
                   'GPU_FALLBACK stage=rhf reason=nonresident backend=native\n'
                   f'CUDA_CAS_OPTIONS precision={mode} preconditioner={"adaptive" if mode == "fast" else "fp64"}\n'
                   'CUDA_CASSCF FP64\n'
                   f'CASPT2_GPU_REQUEST ozaki=1 moduli=20 iteration_moduli={iteration}\n'
                   'CAS_RESPONSE_Z_PAIRS backend=fp64 moduli=0 requested=20 int8_calls=0 probes=1\n'
                   f'CAS_RESPONSE_CI shared=0 requested={14 if mode == "fast" else 20} int8_calls=1 probes=2\n')
            self.assertFalse(list(precision_errors(observe(log, [])['coverage'], mode, 'xms-caspt2')))
            for old, new in (('ozaki=1', 'ozaki=0'), ('backend=fp64', 'backend=ozaki'),
                             ('int8_calls=1', 'int8_calls=-1'), ('probes=2', 'probes=1.5'),
                             ('probes=2', 'probes=2 slab_probes=3'), ('int8_calls=1', 'int8_calls=1 slab_int8=2')):
                with self.subTest(mode=mode, old=old, new=new):
                    scope = observe(log.replace(old, new), [])['coverage']
                    self.assertTrue(list(precision_errors(scope, mode, 'xms-caspt2')))

    def test_stage_dispatch_and_fallback(self):
        log = ('diagnostic CUDA DF-RHF device=0\nCUDA_CASSCF FP64\n'
               'CUDA_CI_ROUTE selected=streamed\nCUDA_CI_ROUTE selected=host reason=incompatible_table\n'
               'CASPT2_GPU_K2EXT_PLAN backend=fp64 moduli=0\nCASPT2_GPU_FOCK backend=cuda\n'
               'CASPT2_GPU_RDM backend=cpu\nCASPT2_GPU_RDM backend=cuda\n')
        row = check('xms-caspt2', log + XMS)
        row['backend'] = 'gpu'
        self.assertEqual(_backends(row), dict(rhf='cpu', casscf='cuda', ci='cpu', fock='cuda',
                                              k2ext='unreported', rdm='mixed', amplitudes='cpu'))
        row['backend'] = 'cpu'
        row['coverage']['stages'] = _backends(row)
        self.assertIn('Unexpected CUDA activity in CPU job', list(_backend_errors(row, dict(precision_schema=2))))
        log += 'GPU_FALLBACK stage=casscf backend=cpu reason=memory\n'
        row = check('casscf', log + CAS)
        row['backend'] = 'gpu'
        self.assertEqual(_backends(row)['casscf'], 'cpu')

    def test_gpu_steps_do_not_certify_a_resident_solve(self):
        residual = 'CASPT2_GPU_RESIDUAL state=0 steps=3 reason=none\n'
        subspace = 'CASPT2_GPU_SUBSPACE state=1 steps=3 reason=none\n'
        text = (residual + subspace + XMS.replace('gpu_steps=0', 'gpu_steps=3', 2)
                + 'CAS_RESPONSE_STAGE name=z calls=3 failed=0\nCAS_RESPONSE backend=cuda\n')
        # The same state and iteration count occur in T and both adjoints.
        # The labelled batch attempt cannot certify a sequential retry.
        text += residual.replace('reason=none', 'reason=none phase=lambda target=0') + residual
        for title in ('force 1 1', 'nacme 0 1'):
            text += subspace
            for i in range(3):
                text += f'CASPT2_LAMBDA_STATE state={i} converged=1 residual=3e-13 iters=3 gpu_steps={3 if i < 2 else 0}\n'
            text += ('Z_NATIVE_RESIDUAL threshold=1e-10 orbital_rms=2e-11 scaled_ci_rms=3e-12 iterations=6 converged=1\n'
                     f'CAS_DERIVATIVE {title} ' + '0 0 1 '*12 + '\nCAS_SPECTRUM -3 -2 -1\n')
        row = check('xms-caspt2', text, ['gradient', 'nac'])
        row['backend'] = 'gpu'
        scope = row['coverage']
        self.assertEqual(scope['gpu_amplitude_states'], [0])
        self.assertEqual(scope['mixed_amplitude_states'], [1])
        self.assertEqual(scope['host_amplitude_states'], [2])
        self.assertEqual([scope[k + '_lambda_rhs'] for k in ('gpu', 'mixed', 'host', 'unreported')], [1, 2, 2, 1])
        stages = _backends(row)
        self.assertEqual(stages['amplitudes'], 'mixed')
        self.assertEqual(stages['lambda'], 'unreported')
        self.assertEqual(stages['response'], 'cuda')
        scope['CAS_RESPONSE_STAGE'][0]['failed'] = 1
        self.assertEqual(_backends(row)['response'], 'mixed')
        scope['CAS_RESPONSE_STAGE'][0]['failed'] = 3
        self.assertEqual(_backends(row)['response'], 'cpu')

    def test_legacy_read_only(self):
        plan = dict(method='rhf', tasks=['energy'], precision='ozaki18', reuse_df=True)
        row = dict(case='oxirane', backend='gpu', driver='bagel')
        spec = job('oxirane', 'rhf', ['energy'], 'gpu')
        opt = spec['bagel'][0]['gpu']
        del opt['precision']
        opt.update(reference_metric=True, ozaki2=True, ozaki2_fixed_moduli=18,
                   ozaki2_metric_moduli=18, ozaki2_exchange_moduli=18)
        audit_input(spec, plan, row, {})
        self.assertNotIn('precision', opt)
        with self.assertRaises(ValueError):
            audit_input(spec, dict(plan, precision_schema=2), row, {})
        opt['ozaki2_exchange_moduli'] = 14
        with self.assertRaises(ValueError):
            audit_input(spec, plan, row, {})

    def test_archived_reports_immutable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(case='oxirane', backend='gpu', driver='bagel', sample=1)
            (root/'plan.json').write_text(json.dumps(dict(precision='ozaki18', jobs=[row])))
            (root/'summary.json').write_text('archived')
            self.assertEqual(audit(root)['samples'][0]['execution'], 'incomplete')
            self.assertEqual((root/'summary.json').read_text(), 'archived')
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['plan.json', 'summary.json'])
            (root/'plan.json').write_text(json.dumps(dict(precision_schema=3, jobs=[row])))
            with self.assertRaisesRegex(ValueError, 'precision schema'):
                audit(root)
            self.assertEqual((root/'summary.json').read_text(), 'archived')

    def test_accurate_reference(self):
        row = dict(backend='gpu', execution='completed', convergence='converged', solver_errors=[],
                   operator_accuracy='within_target', case='dz', path='gpu/dz-1',
                   energies={'xms': [1., 2.]}, vectors={'nac': [1., 0., 0.]})
        plan = dict(precision='accurate', precision_schema=2, method='xms-caspt2', tasks=['energy', 'nac'])
        ref = dict(plan=plan, samples=[row])
        cand = dict(plan=dict(plan, precision='fast'),
                    samples=[dict(row, vectors={'nac': [-1., 0., 0.]})])
        results = gpu_differences(ref, cand)
        self.assertEqual(results[-1]['phase'], -1)
        self.assertEqual([d['item'] for d in results], ['E0', 'E1', 'E1-E0', 'atom_1'])
        with self.assertRaises(ValueError):
            gpu_differences(cand, ref)
        with self.assertRaises(ValueError):
            gpu_differences(dict(ref, samples=[dict(row, solver_errors=['invalid'])]), cand)
        with self.assertRaises(ValueError):
            gpu_differences(ref, dict(cand, plan=dict(plan, tasks=['gradient'])))
        with self.assertRaisesRegex(ValueError, 'precision schemas'):
            gpu_differences(ref, dict(cand, plan=dict(plan, precision_schema=1)))
        with self.assertRaisesRegex(ValueError, 'own GPU reference'):
            gpu_differences(ref, ref)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'plan.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'separate run directory'):
                report(root, False, root/'alias'/'..')

    def test_unpaired_after_failed_comparison(self):
        row = dict(case='fulvene', backend='gpu', path='gpu/fulvene-1', execution='completed',
                   convergence='converged', solver_errors=[], timing='missing', stages_s={},
                   vectors={}, energies=dict(casscf=[-1., 0., 1.]))
        bad = dict(row, solver_errors=[], path='gpu/fulvene-2', energies=dict(casscf=[-1.]))
        groups, diffs = summarize([row, bad])
        self.assertEqual((row['accuracy'], bad['accuracy']), ('unpaired', 'unavailable'))
        self.assertFalse(diffs)
        self.assertFalse(groups['fulvene'])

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
                              'echo "GPU_REQUEST device=0 precision=fast"\n'
                              'echo "GPU_FALLBACK stage=rhf reason=nonresident backend=native"\n'
                              'echo "CUDA DF-RHF device=0"\n'
                              f'echo "{RHF.replace("-1.3", "-1.300000005")}"\nelse\necho "{RHF}"\nfi\n')
            binary.chmod(0o700)
            args = ['run','--output',str(root),'--threads','1','--method','rhf','--cases','watertz','fulvene',
                    '--repeat','2','--cpu-binary',str(binary),'--gpu-binary',str(binary),'--lock',str(Path(tmp)/'lock')]
            self.assertEqual(main(args), 0)
            summary = json.loads((root/'summary.json').read_text())
            self.assertEqual(len(summary['samples']), 8)
            self.assertEqual(summary['plan']['precision_schema'], 2)
            self.assertTrue(all(not r['accepted'] for r in summary['samples']))
            self.assertEqual(summary['samples'][1]['accuracy'], 'over_target')
            self.assertEqual(summary['cases']['fulvene']['gpu']['n'], 2)
            self.assertGreater(summary['cases']['watertz']['speedup'], 0)
            self.assertEqual(main(['report','--runs',str(root.parent)]), 0)
            status = root/'gpu/fulvene-2/exit.json'
            original = status.read_text()
            edited = json.loads(original)
            del edited['wall_s']
            edited.update(accepted=True, accuracy='within_target', backend='cpu')
            status.write_text(json.dumps(edited))
            incomplete = audit(root)
            entry = next(r for r in incomplete['samples'] if r['path'] == 'gpu/fulvene-2')
            self.assertEqual((entry['backend'], entry['timing'], entry['accepted']), ('gpu', 'missing', False))
            self.assertEqual(incomplete['cases']['fulvene']['gpu']['n'], 1)
            status.write_text(original)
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
