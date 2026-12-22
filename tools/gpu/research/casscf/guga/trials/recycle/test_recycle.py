"""Host checks for the recycle policy using its actual control flow, no GPU."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from overlay import CI, HERE, once, transform

sys.path.insert(0, str(HERE.parents[1]))

# The parent overlay has the same filename as this module.
from importlib.util import module_from_spec, spec_from_file_location
spec = spec_from_file_location('guga_base', HERE.parents[1] / 'overlay.py')
base = module_from_spec(spec)
spec.loader.exec_module(base)


class Recycle(unittest.TestCase):
    def test_overlay(self):
        for variant in ('auto', 'pair', 'split'):
            code = transform(base.generate(variant))
            self.assertEqual(code.count('DAV_RECYCLE'), 1)
            self.assertEqual(code.count('rotate_panel(dav.saved)'), 1)
            self.assertIn('dav.recycle=true;', code)
            code = (CI / 'davidson.cuh').read_text()
            self.assertEqual(code.count('count=states+restore('), 1)
            self.assertEqual(code.count('remember(blas,n,states,'), 1)
            self.assertEqual(code.count('CUDA_CI_DAVIDSON_FALLBACK'), 1)
            self.assertIn('apply(vectors.p,products.p,states);', code)
            self.assertIn('apply(q,hq,count,true);', code)
            self.assertIn('if (recycle && restarts==prior_restarts && !mixed)', code)
            self.assertIn('if (audit.active)', code)
            self.assertLess(code.index('if (audit.active)'), code.index('remember(blas,n,states,'))

    def test_cpu_policy(self):
        # Reuse the exact C++ policy with an ordinary, synchronous launch
        # for append and tiny scalar matrix products in column-major order.
        body = once((CI / 'history.cuh').read_text(),
                    'append<<<dim3((n+255)/256,saved),256>>>', 'append_host')
        source = once((HERE / 'host.cc.in').read_text(), '// insert history', body)
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            exe = Path(folder) / 'test_recycle'
            subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-x', 'c++',
                            '-', '-o', str(exe)], text=True, input=source, check=True)
            subprocess.run([str(exe)], check=True)


if __name__ == '__main__':
    unittest.main()
