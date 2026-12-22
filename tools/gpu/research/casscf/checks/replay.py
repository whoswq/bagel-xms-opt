"""Build an instrumented, standalone CUDA translation unit from the production kernels."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from short_probe import CUDA, backend, inline_cuda

events = r'''
static cudaEvent_t stages[6];
static void stamp(int i) {check(cudaEventRecord(stages[i]));}
'''
s = (Path(sys.argv[1]) if len(sys.argv)>1 else CUDA/'resident.cuh').read_text()
for header in ('df/schedule.cuh', 'df/trial_methods.cuh'):
    s = inline_cuda(s, header, (CUDA/header).read_text())
fock = s.index('  bool build_fock(')
for i,needle in enumerate(['    transform(k);','    if (keep) {', '    lx.upload(fock,nn);',
                           '    lx.download(fock,nn);']):
    pos = s.index(needle, fock)
    s = s[:pos]+f'    stamp({i});\n'+s[pos:]
for i,needle in enumerate(['    transform(o);','    // Term 1:', '    // The term-2 half','    measure(5);']):
    assert s.count(needle)==1
    s=s.replace(needle, f'    stamp({[0,2,3,5][i]});\n'+needle)
s=s.replace('    transform(o);','    transform(o);\n    stamp(1);')
pos=s.index('    check(cudaGetLastError());', s.index('    cas_swap<<<'))
print(backend(events+s[:pos]+'    stamp(4);\n'+s[pos:]))
print(Path(__file__).with_name('replay.cc').read_text())
