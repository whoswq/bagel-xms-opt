#!/usr/bin/env python3
"""Re-solve the first five singlets on a final CAS(10,10) MO frame.

Use the same CPU spectral tensor as the SA2 trajectory scan. Compare with
all five roots at the SA3-CAS(10,10) reference for each geometry symmetry.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CAS = HERE.parents[1]


def replay(args):
    sys.path.insert(0, str(HERE.parent / 'stability'))
    sys.path.insert(0, str(CAS / 'abcd'))
    from response import Large
    from roots import record
    from overlap import array, occupations, inner, Snapshot
    from symmetry import representation

    folder = args.run / 'snapshots'
    mol, _, cas = json.loads((args.run / 'input.json').read_text())['bagel']
    if (cas['nact'], cas['nclosed'], cas['nspin']) != (10, 83, 0):
        raise ValueError('Expected a singlet TPE CAS(10,10) run')
    nstate = cas['nstate']
    log = (args.run / 'run.log').read_text()
    if 'Second-order optimization converged.' not in log or 'EXCEPTION RAISED' in log:
        raise ValueError('Incomplete run')
    row, = re.findall(r'^CAS_FINAL (.+)$', log, re.M)
    step, rms, *energies = map(float, row.split())
    if not (0 <= rms < cas['thresh'] and len(energies) == nstate):
        raise ValueError('Unexpected convergence or state count')
    mo = array(folder / 'final.mo', (778, 93))
    ci = array(folder / 'final.ci', (63504, nstate))
    bits = tuple(occupations(folder / s, 10) for s in ('alpha.txt', 'beta.txt'))
    h = array(args.common / 'H.bin', (778, 778))
    metric = array(args.common / 'S.bin', (778, 778))
    u = np.linalg.cholesky(metric).T
    enuc = array(args.common / 'enuc.bin', (1,))[0]
    ell = np.memmap(args.common / 'L.bin', dtype='<f8', shape=(778, 778, 2876), mode='r')
    dig = hashlib.sha256(ell).hexdigest()
    if dig != json.loads((CAS / 'abcd/results.json').read_text())['runs']['cpu-D']['l_digest']:
        raise ValueError('Unexpected DF tensor')
    solver = Large(args.table, nstate)
    ref = json.loads((HERE / 'refined.json').read_text())['replay']
    if solver.sha256 != ref['csf_sha256']:
        raise ValueError('Unexpected CSF table')
    half = (mo.T @ ell.reshape(778, -1)).reshape(93, 778, 2876)
    m = mo.T @ half
    del half
    hmo = mo.T @ h @ mo
    rho = np.einsum('iiP->P', m[:83, :83])
    core = (enuc + 2. * np.trace(hmo[:83, :83]) + 2. * rho @ rho
            - np.einsum('ijP,ijP->', m[:83, :83], m[:83, :83]))
    ac = m[83:, :83].reshape(10, -1)
    aa = m[83:, 83:].reshape(100, -1)
    f = hmo[83:, 83:] + 2. * (aa @ rho).reshape(10, 10) - ac @ ac.T
    v = (aa @ aa.T).reshape(10, 10, 10, 10)
    w, z, _, residual = solver.solve(f, v)
    result, det = record(solver, w, z, core, residual, ci)
    error = w[:nstate] + core - energies
    if not np.all(np.abs(error) < 1.e-7):
        raise ValueError(f'Inconsistent fixed-orbital energies {error}')
    result.update(iteration=int(step), original=energies, rms=rms, delta=error.tolist(),
                  L_sha256=dig, csf_sha256=solver.sha256, active=cas['active'],
                  snapshot_sha256={s: hashlib.sha256((folder/s).read_bytes()).hexdigest()
                                   for s in ('final.mo', 'final.ci')})
    ops, _ = representation(mol['geometry'], metric, h)
    left = Snapshot(u @ mo, det, bits).normalized(83)
    result['vs_expanded'] = {}
    with np.load(args.reference) as fixed:
        archived = json.loads(str(fixed['report']))
        if (archived['snapshot_sha256'] != ref['snapshot_sha256']
                or archived['csf_sha256'] != solver.sha256):
            raise ValueError('Inconsistent SA3 reference')
        for k, op in ops.items():
            right = Snapshot(u @ op @ fixed['mo'], fixed['det'], bits).normalized(83)
            overlap = inner(left, right, 83)
            result['vs_expanded'][k] = dict(
                abs_overlap=np.abs(overlap).tolist(),
                S12_singular=np.linalg.svd(overlap[1:3, 1:3], compute_uv=False).tolist())
    result['best_S12'] = max(result['vs_expanded'], key=lambda k: np.linalg.norm(
        result['vs_expanded'][k]['S12_singular']))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('common', 'table', 'run', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    parsed = parser.parse_args()
    answer = replay(parsed)
    parsed.output.write_text(json.dumps(answer, indent=2, allow_nan=False) + '\n')
    print('Fixed five-root gaps', answer['gaps'], 'GPU deviations', answer['delta'])
