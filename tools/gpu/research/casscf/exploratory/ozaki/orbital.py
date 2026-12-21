"""Independent fixed-CI orbital Hessian using the TPE SA3 low-curvature study."""
import argparse
from pathlib import Path
import json
import sys

import numpy as np

from report import HVP_LABELS

n, q, nc, no = 778, 2876, 83, 93
trials = ('mode', 'gradient')


def setup(root):
    sys.path.insert(0, str(root/'next/tools/gpu/research/casscf/stability'))
    from full import mixed_density
    from singlet import Singlet

    fixed = np.load(root/'sa3-1220/large/fixed/expanded.npz')
    c = np.fromfile('coeff.bin').reshape(n, n).T
    if not np.array_equal(c[:, :no], fixed['mo']):
        raise ValueError("The orbitals and the CI record do not share a gauge")
    solver = Singlet(root/'cas-all-1219/tables/cas10-10.bgcsf', 10, 5)
    roots = solver.p @ fixed['det'][:3].reshape(3, -1).T
    if not np.linalg.norm(roots.T @ roots-np.eye(3)) <= 1e-10:
        raise ValueError("Invalid states")
    d, g = solver.densities(roots*np.sqrt(2./3.))
    del solver
    if not abs(d.trace()-10.) <= 1e-10:
        raise ValueError("Wrong RDM normalization")
    h = np.fromfile(root/'stability-1220/H.bin').reshape(n, n)
    l = np.memmap(root/'stability-1220/L.bin', dtype='<f8', mode='r', shape=(n,n*q))
    x = c[:, :no]
    lo = (x.T @ l).reshape(no, n, q).transpose(1, 0, 2).copy().reshape(n, no*q)
    lo.tofile('occupied.bin')
    pair = (x.T @ lo).reshape(no, no, q)
    rhs = mixed_density(pair, d, g).reshape(no, no*q)
    pair[nc:,nc:] = np.einsum('abcd,cdP->abP',g,pair[nc:,nc:],optimize=True)
    pair.tofile('pair.bin')
    rhs.tofile('rhs.bin')
    d.tofile('d.bin')
    g.tofile('g.bin')
    dm = 2*np.eye(no)
    dm[nc:, nc:] = d
    f = np.zeros((n, n))
    f[:, :no] = c.T @ (h @ x @ dm + lo @ rhs.T)
    np.savez('constant.npz', h=h, f=(f+f.T)*.5, dm=dm)
    print("active trace", d.trace(), "pair norm", np.linalg.norm(pair), flush=True)


def compare(value, reference, split):
    err = float(np.linalg.norm(value-reference))
    norm = float(np.linalg.norm(value))
    scale = max(norm, float(np.linalg.norm(reference)))
    limit = 1e-12*max(scale, 1.)
    return dict(norm=norm, difference_norm=err, relative=err/scale, threshold=limit,
                failed=int(err > limit), abs_fallback=int(1e-12*scale < err <= limit),
                vs_split_norm=float(np.linalg.norm(value-split)))


def analyze(root, stage):
    response = stage != "hvp"
    ref = np.load(root/'sa3-1220/large/refined/expanded.npz')
    if not response:
        with np.load('constant.npz') as a:
            h, f, dm = [a[k] for k in ('h', 'f', 'dm')]
    p, r, c = [ref[k] for k in ('p','q','coeff')]
    checks = {}
    for name in trials:
        v = ref[name]/np.linalg.norm(ref[name])
        k = np.zeros((n,n))
        k[p,r], k[r,p] = v, -v
        t = np.fromfile(name+'.bin').reshape(no, n).T
        if not np.linalg.norm(c @ k[:, :no]-t) <= 1e-12:
            raise ValueError("Inconsistent trial")
        if not response:
            fixed = -k @ f
            base = h @ t @ dm

        def read_image(mod):
            suffix = 'response' if response else 'image'
            df = np.fromfile(f'{name}.{mod}.'+suffix).reshape(no,n).T
            if response:
                # The Y-dependent piece of orbital/hessian.cuh only.
                # Preserve p,r ordering across both diagnostics.
                u = np.zeros((n,n))
                u[:, :no] = c.T @ df
                image = 8*(u[p,r]-u[r,p])
            else:
                u = fixed.copy()
                u[:, :no] += c.T @ (base+df)
                image = 2*(u[p,r]-u[r,p])
            if not np.isfinite(image).all() or len(image) != 64535:
                raise ValueError("Incomplete HVP")
            return df, image

        df_ref, reference = read_image("full")
        df_split, split = read_image("split")
        result = dict(dim=len(v), rayleigh=float(v @ reference),
                      norm=float(np.linalg.norm(reference)), comparisons={},
                      df_norm=float(np.linalg.norm(df_ref)), df_comparisons={})
        if name == 'mode' and not response:
            prior = json.loads((root/'sa3-1220/large/checked/expanded.json').read_text())
            if not abs(result['rayleigh'] - prior['fixed']) <= 1e-9:
                raise ValueError("Inconsistent fixed-CI curvature")
        for mod in HVP_LABELS:
            df, image = read_image(mod)
            result['comparisons'][mod] = compare(image, reference, split)
            result['df_comparisons'][mod] = compare(df, df_ref, df_split)
        checks[name] = result
    print(json.dumps(checks, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=('setup','hvp','response'))
    args = parser.parse_args()
    if args.stage == 'setup':
        setup(args.root.resolve())
    else:
        analyze(args.root.resolve(), args.stage)
