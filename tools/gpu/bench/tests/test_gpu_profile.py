"""XMS graph model and single-device trace import."""
import sqlite3
import unittest

from tools.sequant_pass.v2.gpu_profile import build, trace, union


class ProfileTests(unittest.TestCase):
    def test_concurrent_streams(self):
        self.assertEqual(union([(50, 60), (3, 7), (1, 20), (18, 31)]), (59, 40))
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        for table in ('KERNEL', 'MEMCPY', 'MEMSET'):
            db.execute(f'CREATE TABLE CUPTI_ACTIVITY_KIND_{table} (deviceId,start,end,copyKind,bytes)')
        db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,10,20,NULL,NULL)')
        db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0,5,15,1,100),(0,30,40,2,80)')
        db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, end)')
        db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (0, 15), (11, 21), (19, 23), (39, 101)')
        values = trace(db)
        self.assertAlmostEqual(values['idle_s'], 1.e-8)
        self.assertAlmostEqual(values['idle_in_runtime_s'], 3.e-9, places=15)
        self.assertAlmostEqual(values['idle_outside_runtime_s'], 7.e-9, places=15)
        self.assertEqual((values['h2d_GBs'], values['d2h_GBs']), (10, 8))
        db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (1,0,8,NULL,NULL)')
        with self.assertRaises(ValueError):
            trace(db)

    def test_joint_graph(self):
        text = """
GPU_REQUEST device=0 precision=fast
* nclosed : 12
* nact : 6
* nvirt : 200
* freezing 4 orbitals
CUDA_CAS_DEVICE sm=8 copy_GBs=100 fp64_GFLOPs=400 int8_GOPs=10000 launch_us=3
CASPT2_GPU_COST calibrated=1 budget=1024 peak=512 upload=800 download=200 products=4 flops=3000 gemm_bytes=20 pack_bytes=60 native_us=4 candidate_us=2 candidates=2 probes=1 rejected=0 int8_calls=0
"""
        activity = dict(h2d_GBs=10, d2h_GBs=5)
        profile = build(text, 24, activity)
        self.assertEqual(profile['n_closed'], 8)
        self.assertEqual(profile['link_GBs'], 5)
        self.assertEqual(profile['graph']['fp64_flop_per_byte'], 4)
        self.assertAlmostEqual(profile['graph']['transfer_model_s'], 120.e-9)
        self.assertEqual(profile['graph']['int8_calls'], 0)
        with self.assertRaises(ValueError):
            build(text.replace('budget=1024', 'budget=32'), 24, activity)
