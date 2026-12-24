import unittest
from tools.gpu.bench.timings import observe


class Timings(unittest.TestCase):
    def test_phase_memory(self):
        row = observe("""
CASPT2_RDM_ROOTS states=3 full_bytes=26038120680 kept_bytes=66254760
CASPT2_RDM_WINDOW bra=2 transition=0 kets=2 bytes=13030102800
CAS_RESPONSE_PHASE phase=lambda_batch free=11900000000 pinned=200 released=800 available=9500000000
CASPT2_GPU_BUDGET phase=lambda_batch worker=6200000000 planned=3 teams=1 share=0 available=9500000000
CAS_RESPONSE_PHASE phase=Z free=18000000000 pinned=0 released=4096 available=4500000000
""", ['gradient', 'nac'])
        r = row['resources']
        self.assertEqual(r['CASPT2_RDM_ROOTS'][0]['kept_bytes'], 66254760)
        self.assertEqual(r['CASPT2_RDM_WINDOW'][0]['transition'], 0)
        self.assertEqual(r['CASPT2_GPU_BUDGET'][0]['teams'], 1)
        self.assertEqual([e['phase'] for e in r['CAS_RESPONSE_PHASE']], ['lambda_batch', 'Z'])
        self.assertEqual(row['coverage']['CAS_RESPONSE_PHASE'][1]['available'], 4500000000)

    def test_z_action_details(self):
        row = observe("""
  orb  : fullz=999
CAS_RESPONSE_Z_GRAM rows=8191 roots=3 splits=14 selected=split error=2.8e-15
CAS_RESPONSE_Z_FULLZ rows=200288 basis=468 occ=88 splits=8 selected=split error=5e-15
CAS_RESPONSE_CI_ROWS rows=2760615 states=2 outer=204104 slab=2048 offset_bits=32
CASPT2_GPU_RESIDUAL state=0 phase=lambda schur_borrow=1 schur_joint=1 lambda_summary=1 sigma_saved_rows=134715648
ZCASSCF_PROFILE calls=33 solve=8.000s apply=7.000s (other_solver=1.000s)
  trial: first=2.200 gram=0.400 (sub=2.600)
  amat : total=1.000 (full=0.000 2rdm=0.120)
  orb  : tmp01=0.800 fullz=1.200 1e=0.200 (sub=2.200)
  fin  : sig_gemm=0.200 sig_red=1.000 (sub=1.200)
ZCASSCF_PROFILE calls=12 solve=4.000s apply=3.000s
  trial: first=0.700
other output
  orb  : fullz=999
""", ['gradient', 'nac'])
        self.assertEqual(row['coverage']['CAS_RESPONSE_Z_GRAM'][0]['selected'], 'split')
        self.assertEqual(row['coverage']['CAS_RESPONSE_Z_FULLZ'][0]['selected'], 'split')
        self.assertEqual(row['resources']['CAS_RESPONSE_CI_ROWS'][0]['offset_bits'], 32)
        residual = row['resources']['CASPT2_GPU_RESIDUAL'][0]
        for key in ('schur_borrow', 'schur_joint', 'lambda_summary'):
            self.assertEqual(residual[key], 1)
        self.assertEqual(residual['sigma_saved_rows'], 134715648)
        for key, values in {'apply': [7., 3.], 'trial.first': [2.2, .7], 'amat.2rdm': [.12],
                            'orb.fullz': [1.2], 'fin.sub': [1.2]}.items():
            self.assertEqual(row['stages_s']['ZCASSCF_PROFILE.' + key], values)

    def test_shared(self):
        log = """
    * METHOD: FORCES        11.22
    - CASPT2 lambda equation      0.80
    - CASPT2 lambda equation      0.20
    - Z-CASSCF solve (nested)       2.00
    - Z-CASSCF solution             2.05
    - Effective densities        0.00
    * CASPT2 lambda_batch solved K=2 targets (5 states, op_calls=92, spectators=0) in 1.50 s
CAS_RESPONSE backend=cuda errors=0 peak_bytes=41 h2d_bytes=50 d2h_bytes=20
CASPT2_GPU_FOCK backend=cuda source=casscf reason=none abs_fallback=0
"""
        row = observe(log, ['energy', 'gradient', 'nac'])
        self.assertEqual(row['derivative_s']['shared'], {
            'Z-CASSCF solution': 2.05, 'Effective densities': 0., 'lambda_batch': 1.5})
        self.assertEqual(row['derivative_s']['gradient'], {'CASPT2 lambda equation': .8})
        self.assertEqual(row['derivative_s']['nac'], {'CASPT2 lambda equation': .2})
        self.assertEqual(row['upper_bounds_s']['Effective densities'], .005)
        self.assertFalse(row['coverage']['fallback'])
        self.assertEqual(row['resources']['CAS_RESPONSE'][0]['h2d_bytes'], 50)

    def test_derivative_routes(self):
        tags = ('CASPT2_V2_DIAG', 'CASPT2_GPU_DECI', 'CUDA_CAS_PAIRS',
                'CUDA_CAS_HESSIAN', 'CUDA_CAS_HESSIAN_FINISH', 'CUDA_CI_TR',
                'CASPT2_GPU_DENSITY', 'CASPT2_GPU_DENOM', 'CAS_RESPONSE_CI', 'CASPT2_GPU_SERIAL',
                'CASPT2_GPU_COST', 'CASPT2_GRAD_DF', 'CASPT2_GRAD_DF_CHECK', 'CASPT2_GPU_SCHUR',
                'CAS_RESPONSE_BATCH', 'CAS_RESPONSE_CI_ACTION', 'CAS_RESPONSE_DF3', 'CAS_RESPONSE_Y',
                'CAS_RESPONSE_Z_STREAMED', 'CASPT2_GPU_LAMBDA_SOURCE', 'CAS_RESPONSE_CI_ROWS')
        log = '\n'.join(f'{key} n={n}' for n, key in enumerate(tags))
        row = observe(log, ['gradient', 'nac'])
        for n, key in enumerate(tags):
            self.assertEqual(row['coverage'][key], [{'n': n}])
        self.assertNotIn('CAS_RESPONSE', row['coverage'])

    def test_derivative_graph(self):
        row = observe("""
CASPT2_GPU_GRAPH joined=0 fallback=layout
CASPT2_GPU_CI_PLAN outputs=345 remaining=12 mode=deferred
CASPT2_GPU_DECI_OFFLOAD mapped=1024 offset=4096 device=65536 input=32000
CASPT2_GPU_DECI products=103 joined=1 projections=38
CASPT2_GPU_DECI_CHECK density=4 error=3e-12 scale=4 failed=0
CASPT2_GPU_DECI_CHECK step=29 error=1e-12 scale=0 failed=1
CASPT2_GRAD_DF_CHECK matrix=fock failed=0 diff=2.1e-11 scale=4
CASPT2_GRAD_DF_CHECK matrix=gdc failed=1 diff=2e-11 scale=1
""", ['gradient', 'nac'])
        self.assertEqual(row['coverage']['CASPT2_GPU_GRAPH'][0]['fallback'], 'layout')
        self.assertEqual(row['coverage']['CASPT2_GPU_CI_PLAN'][0]['mode'], 'deferred')
        self.assertEqual(row['coverage']['CASPT2_GPU_DECI_OFFLOAD'][0]['mapped'], 1024)
        self.assertEqual(row['coverage']['CASPT2_GPU_DECI'], [dict(products=103, joined=1, projections=38)])
        self.assertEqual([(r['item'], r['accuracy']) for r in row['operator_checks']],
                         [('deci_density_4', 'within_target'), ('deci_step_29', 'over_target'),
                          ('grad_df_fock', 'within_target'), ('grad_df_gdc', 'over_target')])

    def test_resident_response(self):
        row = observe("""
CASPT2_GPU_RESIDUAL state=1 reason=none airs_flat=1 device_layout=1 phase=lambda target=0
CASPT2_GPU_RESIDENT_AUDIT state=1 device_layout=1 checked=8 failed=0
CAS_RESPONSE_Z_WORKSPACE old_bytes=2147483648 bytes=8589934592
CAS_RESPONSE backend=cuda peak_bytes=5368709120
""", ['gradient', 'nac'])
        usage = row['resources']
        self.assertEqual(usage['CAS_RESPONSE_Z_WORKSPACE'][0]['bytes'], 8589934592)
        self.assertEqual(usage['CAS_RESPONSE'][0]['peak_bytes'], 5368709120)
        self.assertEqual(usage['CASPT2_GPU_RESIDUAL'][0]['airs_flat'], 1)
        self.assertEqual(row['coverage']['CASPT2_GPU_RESIDENT_AUDIT'][0]['checked'], 8)

    def test_counters(self):
        text = """
    [CASOPT_PROF] macros=2 micros=8 micro=0.400s(hc=0.12,K=0.00) macro_sum=1.000s rejected=1 hvp=0.312s | sigmas(dav=2,semi=1)
    AVAS_TIMING backend=cpu projection=0.001 select=0.02 rotation_checks=0.014 reused_overlap=1
    CUDA_CAS_ERI checked=10 norm_error=2e-11 abs_fallback=0 failed=1 target=1e-11
    CUDA_CASSCF OzakiII-18 trial_moduli=13
    CASPT2_RESIDUAL_TARGET kind=T state=2 input=1e-10 effective=1e-11 schur=1
"""
        row = observe(text, ['energy'])
        self.assertEqual(row['work']['macros'], 2)
        self.assertEqual(row['work']['sigmas'], dict(dav=2, semi=1))
        self.assertEqual(row['stages_s']['CASSCF.micro_mean'], [.05])
        self.assertEqual(row['stages_s']['CASSCF.macro_mean'], [.5])
        self.assertEqual(row['stages_s']['CASSCF.hvp'], [.312])
        self.assertEqual(row['coverage']['cas_trial_moduli'], 13)
        self.assertEqual(row['stages_s']['AVAS_TIMING.projection'], [.001])
        self.assertEqual(row['operator_checks'][0]['accuracy'], 'over_target')
        self.assertEqual(row['effective_thresholds']['CASPT2_RESIDUAL_TARGET'][0]['effective'], 1.e-11)
