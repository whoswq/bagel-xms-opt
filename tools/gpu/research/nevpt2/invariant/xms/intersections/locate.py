"""Find the near-zero gap on each fixed slice, then test both principal directions."""
import argparse
import json
from pathlib import Path

import compare as c
import numpy as np


def fit(steps, gaps, h):
    x, y = np.asarray(steps).T/h
    design = np.array([np.ones_like(x), x, y, x*x, 2*x*y, y*y]).T
    z = np.square(gaps)
    p, _, rank, _ = np.linalg.lstsq(design, z, rcond=None)
    a = np.array([[p[3], p[4]], [p[4], p[5]]])/h**2
    eig, axes = np.linalg.eigh(a)
    c.require(rank == 6 and min(eig) > 0, 'gap^2 is not locally positive definite')
    dq = -.5*np.linalg.solve(a, p[1:3]/h)
    return dq, axes.T, dict(half_hessian=a.tolist(), slopes=np.sqrt(eig).tolist(),
                             step=dq.tolist(), max_error_Eh2=float(max(abs(design@p-z))))


def locate(case, method, build, out):
    grid = json.loads((out/f'{case}_grid.json').read_text())
    center = out/f'{case}-center'
    cas = grid['points']['center']['input']['bagel'][2]
    ci = c.reconstruct(center, cas)[0]['ci']
    roots = cas['nstate']
    samples = []

    def sample(q, final=False):
        folder = out/f'{case}-{method}-{len(samples):02d}'
        folder.mkdir()
        c.inputs(case, folder, q)

        if method == 'xms' and not final:
            log = c.execute(folder, 'integrated', build/'BAGEL', 'integrated.json')
            diag = c.convergence(log, roots)
            e, it = c.xms(log, roots)
            diag['xms'] = it
        else:
            log = c.execute(folder, 'reference', build/'BAGEL', 'reference.json')
            c.execute(folder, 'export', out/'probe', 'ref', 'export')
            if final:
                c.execute(folder, 'xms', out/'probe', 'ref', 'smith.json')
                c.execute(folder, 'overlap', build/'overlap', center/'ref', 'ref')
                return c.measure(folder, ci)[0]
            diag = c.convergence(log, roots)
            data, archived, checks = c.reconstruct(folder, cas)
            if method == 'balanced':
                result = c.accelerated.solve(**data, order='balanced', eta=1.e-6, device='cpu', s=100.)
            else:
                result = c.dyall.solve(**data, contraction='full', device='cpu', s=100.)
            c.require(np.linalg.norm(result['h0']-np.diag(archived)) < 1.e-9, 'wrong PT reference')
            e = result['energies']
            diag.update(cas_error_Eh=checks['max_cas_spectrum_error_Eh'],
                        residual_Eh=result['residual'])
        gap = float(e[1]-e[0])
        samples.append(dict(offset=q.tolist(), gap_Eh=gap, diagnostics=diag))
        print(folder.name, q, 'gap', gap, flush=True)
        return gap

    initial = list(grid['points'].values())
    steps = np.array([p['step'] for p in initial])
    gaps = [p['gaps_Eh'][method] for p in initial]
    q, _, info = fit(steps, gaps, .01)
    history = [dict(h=.01, origin=[0., 0.], **info)]
    for h in (.001, .00005):
        offsets = steps*(h/.01)
        dq, axes, info = fit(offsets, [sample(q+s) for s in offsets], h)
        history.append(dict(h=h, origin=q.tolist(), **info))
        q += dq
        print('estimated center', q, info, flush=True)
    rays = []
    for axis in axes:
        for radius in (.001, .0005):
            pair = [sample(q+sign*radius*axis) for sign in (-1, 1)]
            rays.append(dict(axis=axis.tolist(), radius=radius, gaps_Eh=pair,
                             slopes=(np.array(pair)/radius).tolist()))
    row = sample(q, final=True)
    return dict(case=case, method=method, unit='rad' if case == 'ethylene' else 'bohr',
                offset=q.tolist(), fits=history, principal_cuts=rays, final=row, samples=samples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=c.CASES, required=True)
    parser.add_argument('--method', choices=('xms', 'balanced', 'full'), required=True)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve(strict=True)
    result = locate(args.case, args.method, args.build.resolve(strict=True), out)
    c.save(out/f'{args.case}_{args.method}.json', result)
