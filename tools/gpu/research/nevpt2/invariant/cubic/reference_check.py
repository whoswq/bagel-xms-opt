"""Audit CAS stationarity in the molecular determinant space and compare the unchanged scans."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pyscf import fci

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / 'fci_set'), str(BASE)]
import prepare
from benchmark import parse_smith, save, require
from verify import state_check


def check_log(text):
    require('MKL ERROR' not in text and 'EXCEPTION' not in text, 'failed library call')


def verify_stationarity(folder):
    for name in ('reference', 'xms', 'export'):
        check_log((folder / (name + '.log')).read_text())
    ref = json.loads((folder / 'metadata.json').read_text())['reference']
    with np.load(folder / 'input.npz') as f:
        h, g, c, en = f['h'], f['eri'], f['ci'], float(f['enuc'])
        core, active, na = int(f['nclosed']), int(f['nact']), int(f['nelec'][0])
    n = len(h)
    size = fci.cistring.num_strings(n, na + core)
    require(size**2 <= 50000, 'test determinant space')
    labels = fci.cistring.make_strings(range(active), na)
    idx = fci.cistring.strs2addr(n, na + core, (labels << core) | ((1 << core) - 1))
    dm, tp = np.zeros_like(h), np.zeros_like(g)
    energies = []
    for v in c.T:
        large = np.zeros((size, size))
        large[np.ix_(idx, idx)] = v.reshape(len(idx), len(idx))
        d, t = fci.direct_spin1.make_rdm12(large, n, (na + core,) * 2)
        energies.append(en + np.sum(h * d) + 0.5 * np.sum(g * t))
        dm += d / c.shape[1]
        tp += t / c.shape[1]
    audit = state_check(np.asarray(energies), np.asarray(ref['cas_Eh']))
    # The inactive orbitals are occupied in both spin strings. Rotate the entire
    # integral tensor; only the three interspace blocks have stationarity conditions.
    a = h @ dm + np.einsum('prst,qrst->pq', g, tp)
    block = np.repeat([0, 1, 2], [core, active, n - core - active])
    residual = 2 * np.linalg.norm((a - a.T)[block[:, None] > block[None, :]])
    require(residual < 1.0e-8, f'{folder.name} orbital residual {residual}')
    return dict(energy=audit, orbital_gradient_norm_Eh=residual)


def regression(build, out, row):
    folder = out / row['key']
    folder.mkdir()
    job = row['job']
    save(folder / 'reference.json', job)
    log, _ = prepare.execute(folder, 'reference', build / 'BAGEL', 'reference.json')
    check_log(log)
    ref = prepare.reference_check(log, job['bagel'][2])
    exp, _ = prepare.execute(folder, 'export', build / 'xms_probe', 'ref', 'export')
    check_log(exp)
    ref.update(prepare.integrals(folder, exp, job['bagel'][2]))
    save(folder / 'xms.json', prepare.xms_job(0.2))
    log, _ = prepare.execute(folder, 'xms', build / 'xms_probe', 'ref', 'xms.json')
    check_log(log)
    xms = parse_smith(log)
    require(max(xms['residuals']) <= 1.0e-10, 'XMS solver')
    report = {}
    for name, val, old in [
        ('RHF', [ref['rhf_Eh']], [row['reference']['rhf_Eh']]),
        ('CAS', ref['cas_Eh'], row['reference']['cas_Eh']),
        ('XMS', xms['energies_Eh'], row['xms']['energies_Eh']),
    ]:
        report[name] = state_check(np.array(val), np.array(old))
    report.update(
        orbital=ref['orbital_residual'],
        ci=ref['ci_residuals'],
        rhf=ref['rhf_residual'],
        iterations=xms['iterations'],
        residuals=xms['residuals'],
    )
    print(row['key'], ref['orbital_residual'], max(xms['residuals']), flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('build', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--expanded', type=Path, help='also audit a completed valence.py run')
    args = p.parse_args()
    args.out.mkdir()
    original = json.loads((BASE / 'fci_set/raw.json').read_text())['points']
    result = dict(
        regression={row['key']: regression(args.build.resolve(), args.out.resolve(), row) for row in original}
    )
    if args.expanded:
        result['expanded'] = {
            key: verify_stationarity(args.expanded / key)
            for key, species, _ in prepare.plan()
            if species in ('H6', 'NH3')
        }
    save(args.out / 'reference_check.json', result)
