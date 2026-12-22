"""Assemble the two RDMs and prepare one BAGEL external_rdm orbital step."""
from pathlib import Path
import sys
import re
import json
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'stable'))
from settings import template, write

n, roots = 16, 5
k, p = n*n, n*(n+1)//2
src = Path(sys.argv[1])
packed = np.fromfile(src/'active.bin', '<f8')
h, v = packed[1:p+1], packed[p+1:].reshape(p, p)
pair = np.maximum.outer(np.arange(n), np.arange(n))
pair = pair*(pair+1)//2 + np.minimum.outer(np.arange(n), np.arange(n))
eri = v[pair[:, :, None, None], pair[None, None, :, :]]
bare = h[pair] + .5*np.einsum('ijjl->il', eri)
log = (src/'ci.log').read_text()
if 'converged iterations=' not in log or 'average=' not in log or 'probe failed' in log:
    raise ValueError('Require complete converged CI and all density contractions')
energy = np.array([float(x) for x in re.findall(r'^root=\d+ total=(\S+)', log, re.M)])
data = np.fromfile(src/'density.bin', '<f8').reshape(roots, k+k*k)
if energy.shape != (roots,) or not np.isfinite(data).all() or not np.isfinite(energy).all():
    raise ValueError('Missing or nonfinite results')

errors = []
def compare(a, b):
    scale = max(np.linalg.norm(a), np.linalg.norm(b))
    diff = np.linalg.norm(a-b)
    if not np.isfinite(diff+scale) or diff > 1.e-12*scale:
        raise ValueError(f'Density check failed, {diff=} {scale=}')
    errors.append(diff/scale if scale else 0.)

def unpack(row):
    d = row[:k].reshape((n,n), order='F')
    gram = row[k:].reshape((n,)*4, order='F')
    # Gamma_ijkl = <E_ij E_kl> - delta_jk <E_il>.
    g = gram.swapaxes(0,1) - np.einsum('jk,il->ijkl', np.eye(n), d)
    return d, g

for row, e in zip(data, energy):
    d, g = unpack(row)
    compare(d, d.T)
    compare(g, g.transpose(2,3,0,1))
    compare(g, g.transpose(1,0,3,2))
    compare(np.einsum('ijkk->ij',g), (n-1)*d)
    compare(np.einsum('ijji', g), n*(2-n/2))  # singlet exchange trace
    compare(e-packed[0], np.sum(bare*d)+.5*np.sum(eri*g))

d, g = unpack(data.mean(axis=0))
occ = np.linalg.eigvalsh(d)[::-1]
if occ.min() < -1e-10 or occ.max() > 2+1e-10:
    raise ValueError('SA natural occupation out of range')
print('checks=%d failed=0 abs_fallback=0 worst_relative=%.12g'%(len(errors), max(errors)))
print('SA natural occupations', occ.tolist())
# BAGEL's exchange file interleaves creation and annihilation indices on import.
with open('sa_0_0.rdm1','x') as out:
    for i,j in np.ndindex(d.shape):
        print(i+1,j+1,'%.17g'%d[i,j],file=out)
with open('sa_0_0.rdm2','x') as out:
    for i,j,r,l in np.ndindex(g.shape):
        print(i+1,r+1,j+1,l+1,'%.17g'%g[i,j,r,l],file=out)
mol = json.loads((src/'cpu.json').read_text())['bagel'][0]
default = template('dz')['bagel']
cas = default[-1]
# CSF defers the large unused diagonal. The input parser requires a
# table name, but external_rdm bypasses both loading it and solving CI.
cas['csf_table'] = 'cas16-16.bgcsf'
cas.update(nact=n, nclosed=62, nstate=roots, external_rdm='sa', maxiter=1, restart_cas=True)
cas['casscf_opt'].update(optimizer_model='orbital_ah', orbital_extrapolation=False,
                         gpu=default[0]['gpu'])
write(Path('gpu-step.json'), dict(bagel=[mol,cas]))
