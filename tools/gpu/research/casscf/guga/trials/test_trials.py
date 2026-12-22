"""CPU-only regression checks for the trial generator and acceptance gates."""
import json
from pathlib import Path
from runpy import run_path
import sys
import unittest

from df.balance import reservation
from summary import wide
from generate import emit
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'stable'))
import audit
import test_stable


class Trials(unittest.TestCase):
    def test_shared_memory_budget(self):
        here=Path(__file__).resolve().parent
        choice=run_path(str(here.parent/'choice/overlay.py'))['combined']()
        self.assertIn('const size_t cap=live+available;',choice)
        self.assertIn('MemoryBudget{free,total}.remaining(fraction,device_traffic().live)',choice)
        for tag in ('wide+df','split+df'):
            src=emit(tag)
            self.assertIn('df_trial::cap(live+MemoryBudget{free,total}.remaining(fraction,live))',src)
            self.assertIn('config.matrix_budget(available-est)',src)
        df=run_path(str(here/'df/overlay.py'))['backend']()
        self.assertIn('df_trial::cap(held+MemoryBudget{free,total}.remaining(fraction,held))',df)
        self.assertIn('plan::streamed_layout',df)

    def test_panel_reservation(self):
        mib=1<<20
        old=dict(live=140*mib,ci=40*mib,df=30*mib,cache=10*mib,cap=200*mib,claim=0)
        small=dict(old,live=110*mib,claim=70*mib)
        a=dict(selected=50,original=50,bytes=50*mib,claim=0)
        b=dict(a,selected=20,bytes=20*mib,claim=small['claim'])
        # Need 20 MiB more space. Keep 30 rows instead of 20.
        self.assertEqual(reservation((a,old),(b,small)),50)
        self.assertEqual(reservation((a,dict(old,live=100*mib)),(b,small)),0)
        with self.assertRaises(ValueError):
            reservation((a,old),(b,dict(small,live=109*mib)))

    def test_generation(self):
        for tag, marker in [('split+recycle','dav.carried'), ('wide+csf','maps.apply<true>'),
                            ('split+kernels','GUGA_KERNELS'), ('split+df','CI_DF_BUDGET')]:
            self.assertIn(marker,emit(tag))
        self.assertEqual(emit('split+median'),emit('split'))
        self.assertIn('GUGA_GROUP',emit('split+group5+recycle+csf'))
        self.assertIn('DAV_RECYCLE',emit('wide+recycle+csf'))
        combo=emit('split+kernels+recycle+csf')
        self.assertIn('template<class Operator=FusedSigma>',combo)
        self.assertNotIn('policy.index.shared',combo)
        self.assertEqual(combo.count('maps.apply<'),2)
        self.assertIn('lift(dav.saved',combo)
        self.assertIn('project(dav.saved',combo)
        self.assertIn('compact_maps=true;',combo)
        self.assertIn('dav.recycle=true;',combo)
        with self.assertRaises(ValueError):
            emit('split+csf+recycle')
        with self.assertRaises(ValueError):
            emit('split+oz')

    def test_large_comparison_checks_every_state(self):
        base=dict(input='same', weights=[1/3]*3, gpu_count=1, steps=[], states_Eh=[-1.,0.,1.],
                  gaps_Eh=dict(a=1.,b=2.,c=1.), average_Eh=0., rhf_Eh=-1.)
        cur=dict(base, map='compact=1 types=8')
        self.assertTrue(wide(base,cur)['gpu_comparison_ok'])
        with self.assertRaises(ValueError):
            wide(base,dict(cur, thresholds={'thresh':1.e-10}))
        cur.update(states_Eh=[-1.-2.e-9,0.,1.+2.e-9],
                   gaps_Eh=dict(a=1.+2.e-9,b=2.+4.e-9,c=1.+2.e-9))
        report=wide(base,cur)
        self.assertEqual(report['average_Eh'],0.)
        self.assertEqual(report['final']['states']['failed'],2)
        self.assertEqual(report['final']['gaps']['failed'],3)
        self.assertFalse(report['gpu_comparison_ok'])

    def test_strict_final(self):
        fixture=test_stable.RunTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        path=fixture.fixture('fulvene-gpu-1')
        spec=json.loads((path/'input.json').read_text())
        spec['bagel'][-1]['casscf_opt']['adaptive_fci_thresh']=True
        (path/'input.json').write_text(json.dumps(spec))
        base=(path/'run.log').read_text()
        line='NATIVE_CSF_FCI_DONE roots=3 iterations=4 true_max_rms=1e-12 threshold=1e-10'
        actual=base.replace(line, line.replace('1e-10','1e-6')+'\n'+line)
        actual+='\nadaptive_fci_thresh=on\n'+line+'\n'
        def record(log):
            (path/'run.log').write_text(log)
            (path/'exit.json').write_text(json.dumps(dict(code=0,log_bytes=len(log.encode()))))
        record(actual)
        audit.read_run(path,'fulvene',True,adaptive_fci=True)
        with self.assertRaises(ValueError):
            audit.read_run(path,'fulvene',True)
        for fail in [actual.replace('1e-6','1e-4'),actual.replace('1e-10','1e-6',1),
                     actual.replace(line+'\nSTEP_RESULT 1',line.replace('1e-10','1e-6')+'\nSTEP_RESULT 1'),
                     actual.rstrip()[:-5]+'1e-6\n',actual.replace('thresh=on','thresh=off')]:
            record(fail)
            with self.assertRaises(ValueError):
                audit.read_run(path,'fulvene',True,adaptive_fci=True)


if __name__=='__main__':
    unittest.main()
