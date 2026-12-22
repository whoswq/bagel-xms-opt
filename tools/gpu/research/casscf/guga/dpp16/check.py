"""Compare complete GPU arrays with a small, independent ordered BGCSF01 table."""
import argparse
import re
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('table', type=Path)
mode = parser.add_mutually_exclusive_group()
mode.add_argument('--prepare', action='store_true')
mode.add_argument('--reduce', type=Path, help='make a smaller CI problem from active.bin')
mode.add_argument('--roots', type=Path, help='compare the smaller CI log with CPU energies')
args = parser.parse_args()
with args.table.open('rb') as f:
    if f.read(8) != b'BGCSF01\n':
        raise ValueError('Invalid header')
    n, na, nb, _, m, e = map(int, np.fromfile(f, '<u8', 6))
    if n != 8 or na != 4 or nb != 4 or m != 1764 or e != 81680:
        raise ValueError('Expected CAS(8,8)')
    u = np.fromfile(f, '<u8', m+1)[-1]
    f.seek(12*int(u), 1)
    offsets = np.fromfile(f, '<u8', n*n*m+1)
    columns = np.fromfile(f, '<u4', e)
    values = np.fromfile(f, '<f8', e)
    op = csr_matrix((values, columns, offsets), shape=(n*n*m, m))

p = n*(n+1)//2
rng = np.random.default_rng(4711)
h = rng.normal(size=p)
z = rng.normal(size=(p, p))
v = (z + z.T)/2
if args.prepare:
    with open('test.bin', 'xb') as out:
        np.concatenate(([0.], h, v.ravel())).tofile(out)
    raise SystemExit
pairs = [(i+j*n, j+i*n) for j in range(n) for i in range(j+1)]
ops = [op[i*m:(i+1)*m] for i in range(n*n)]
s = [ops[i]+ops[j] if i != j else ops[i] for i, j in pairs]
if args.reduce:
    # Freeze the first four doubly occupied orbitals. Discard the last
    # four virtuals. Undo and then reapply the normal-order correction.
    packed = np.fromfile(args.reduce, '<f8')
    x = np.arange(16)
    ij = np.maximum.outer(x,x)
    ij = ij*(ij+1)//2 + np.minimum.outer(x,x)
    eri = packed[137:].reshape(136,136)[ij[:,:,None,None],ij[None,None,:,:]]
    one = packed[1:137][ij] + .5*np.einsum('ijjl->il',eri)
    core = packed[0]
    for i in range(4):
        core += 2*one[i,i]
        for j in range(4):
            core += 2*eri[i,i,j,j]-eri[i,j,j,i]
    one += sum(2*eri[:,:,i,i] - eri[:,i,i,:] for i in range(4))
    one -= .5*np.einsum('ijjl->il',eri[:,4:12,4:12,:])
    q, r = np.tril_indices(n)
    h = one[q+4,r+4]
    ix = ij[q+4,r+4]
    v = packed[137:].reshape(136,136)[np.ix_(ix,ix)]
    with open('reduced.bin','xb') as out:
        np.concatenate(([core], h, v.ravel())).tofile(out)

    def action(c):
        b = np.stack([a@c for a in s])
        return h@b + sum(a@x for a,x in zip(s,.5*v@b))

    op8 = LinearOperator((m,m),dtype=float,matvec=action)
    roots, vectors = eigsh(op8,k=5,which='SA',v0=rng.normal(size=m),tol=1e-14)
    residual = max(np.linalg.norm(action(c)-e*c) for c,e in zip(vectors.T,roots))
    if not np.isfinite(residual) or residual>1e-11:
        raise ValueError('CPU reference failed')
    np.savetxt('reference.txt', roots+core, fmt='%.17g')
    print(f'CPU reference max_norm={residual:.7g}')
    raise SystemExit
if args.roots:
    log = args.roots.read_text()
    gpu = np.array([float(x) for x in re.findall(r'^root=\d+ total=(\S+)',log,re.M)])
    cpu = np.loadtxt('reference.txt')
    if gpu.shape!=(5,) or cpu.shape!=(5,) or 'average=' not in log or 'converged iterations=' not in log:
        raise ValueError('Missing roots')
    delta = gpu-cpu
    i,j = np.tril_indices(5,-1)
    gaps = (gpu[i]-gpu[j])-(cpu[i]-cpu[j])
    diff = np.abs(np.concatenate((delta,gaps)))
    failed = np.count_nonzero(~np.isfinite(diff) | (diff>1.e-9))
    print(f'checks={diff.size} failed={failed} abs_fallback=0 max_root={max(abs(delta)):.9g} max_gap={max(abs(gaps)):.9g}')
    raise SystemExit(int(failed>0))
diag = sum(a.diagonal()*x for a, x in zip(s, h))
for i, a in enumerate(s):
    for j, b in enumerate(s):
        diag += .5*v[i, j]*np.asarray(a.multiply(b).sum(axis=1)).ravel()

errors = []
with open('fixed.bin', 'rb') as f:
    def check(ref):
        value = np.fromfile(f, '<f8', ref.size).reshape(ref.shape)
        den = max(np.linalg.norm(ref), np.linalg.norm(value))
        err = np.linalg.norm(ref-value)
        if not np.isfinite(err+den) or err > 1.e-12*den:
            raise ValueError(f'Failed full-array comparison {err=} {den=}')
        errors.append(err/den if den else 0.)

    check(diag)
    for _ in range(5):
        c = np.fromfile(f, '<f8', m)
        ordered = (op@c).reshape(n*n, m)
        b = np.stack([a@c for a in s])
        w = .5*v@b
        check(h@b + sum(a@x for a, x in zip(s, w)))
        check(ordered@c)
        check(ordered@ordered.T)
    if f.read(1):
        raise ValueError('Trailing data')
print(f'checks={len(errors)} failed=0 abs_fallback=0 worst_relative={max(errors):.12g}')
