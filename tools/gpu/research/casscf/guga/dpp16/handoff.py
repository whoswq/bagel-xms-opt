"""Verify the active inputs on each side of the external-density handoff."""
from pathlib import Path
import numpy as np
import sys

def read(f):
    ints = np.fromfile(f, '<f8')
    if ints.size != 1+136+136**2 or not np.isfinite(ints).all():
        raise ValueError(f"Invalid integral packet in {f}")
    x = np.arange(16)
    ij = np.maximum.outer(x,x)
    ij = ij*(ij+1)//2 + np.minimum.outer(x,x)
    return ints[0], ints[1:137][ij], ints[137:].reshape(136,136)[ij[:,:,None,None],ij[None,None,:,:]]

source = read(Path(sys.argv[1])/'active.bin')
before = read('before.bin')
errors = []
for a,b in zip(source,before):
    norm = max(np.linalg.norm(a),np.linalg.norm(b))
    err = np.linalg.norm(a-b)
    if err>norm*1.e-12:
        raise ValueError(f"Mismatched active integrals, {norm=} {err=}")
    errors.append(err/norm if norm else 0.)
print('checks=3 failed=0 abs_fallback=0 relative=',errors)
if Path('next.bin').exists():
    new = read('next.bin')
    print('active change norms', [float(np.linalg.norm(x-y)) for x,y in zip(before,new)])
