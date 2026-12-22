"""Same-reference XMS-CASPT2 and Dyall energy cuts near two S0/S1 crossings."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BAGEL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.update(CUDA_VISIBLE_DEVICES='', I_MPI_FABRICS='shm', I_MPI_PIN='0')
XMS = Path(__file__).resolve().parents[1]
INV = XMS.parent
ROOT = XMS.parents[5]
sys.path[:0] = [str(XMS), str(INV)]

import numpy as np
import pyscf
from pyscf import fci, gto

import accelerated
import dyall
from scalar import krylov
from benchmark import field, reference, require, save, smith
from ethylene.twist import geometry


CASES = ('ethylene', 'benzene')
STEPS = {'center': (0., 0.), 'minus': (-.01, 0.), 'plus': (.01, 0.),
         'down': (0., -.01), 'up': (0., .01),
         'mm': (-.01, -.01), 'mp': (-.01, .01), 'pm': (.01, -.01), 'pp': (.01, .01)}


def inputs(case, folder, step):
    job = reference('lih')
    mol, _, cas, _ = job['bagel']
    mol.update(df_basis='cc-pvdz-jkfit')
    if case == 'ethylene':
        # The tree supplies 6-31G. Add the carbon polarization shell for 6-31G*.
        basis = json.loads((ROOT/'src/basis/6-31g.json').read_text())
        d = gto.basis.load('6-31g*', 'C')[-1]
        require(d == [2, [.8, 1.]], 'unexpected C polarization function')
        basis['C'].append(dict(angular='d', prim=[d[1][0]], cont=[[d[1][1]]]))
        save(folder/'631gd.json', {sym: basis[sym] for sym in ('C', 'H')})
        mol['basis'] = '631gd.json'
        q = json.loads((INV/'ethylene/cpu.json').read_text())['centers']['shared']['delta_rad']
        xyz, labels = geometry(np.array(q)+step), 'CCHHHH'
        cas.update(nclosed=7, nact=2, nstate=3)
    else:
        data = json.loads((INV/'benzene/results/seam-large.json').read_text())
        xyz = np.array(data['crossings']['full']['coordinates_angstrom'])
        xyz += .52917721092*np.einsum('i,ijk->jk', step, data['axes'])
        labels = 'CCCCCCHHHHHH'
        mol['basis'] = '6-31g'
        cas.update(nclosed=18, nact=6, nstate=2, active=[19, 20, 21, 22, 23, 25])
    mol['geometry'] = [dict(atom=s, xyz=x.tolist()) for s, x in zip(labels, xyz)]
    save(folder/'reference.json', job)
    save(folder/'smith.json', smith())
    save(folder/'integrated.json', dict(bagel=job['bagel'][:3]+[smith()['smith']]))


def execute(folder, name, *args):
    with (folder/(name+'.log')).open('xb') as out:
        subprocess.run(args, cwd=folder, stdout=out, stderr=subprocess.STDOUT, check=True)
    log = read_log(folder, name)
    print(folder.name, name, 'OK', flush=True)
    return log


def read_log(folder, name):
    text = (folder/(name+'.log')).read_text(errors='replace')
    require('EXCEPTION' not in text and 'Convergence not reached' not in text and
            'using 1 threads per process' in text, f'check {folder}/{name}.log')
    return text


def generate(build, out, case):
    for name, step in STEPS.items():
        folder = out/f'{case}-{name}'
        folder.mkdir()
        inputs(case, folder, step)
        execute(folder, 'reference', build/'BAGEL', 'reference.json')
        execute(folder, 'export', out/'probe', 'ref', 'export')
        execute(folder, 'xms', out/'probe', 'ref', 'smith.json')
        if name == 'center':
            execute(folder, 'integrated', build/'BAGEL', 'integrated.json')
        else:
            execute(folder, 'overlap', build/'overlap', out/f'{case}-center/ref', 'ref')


def convergence(text, roots):
    require('SCF iteration converged.' in text and 'Second-order optimization converged.' in text,
            'missing orbital convergence')
    hf = re.search(r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)', text)
    require(hf and 0 <= float(hf[2]) < 1.e-11, 'RHF failure')
    return dict(rhf_Eh=float(hf[1]), rhf_residual=float(hf[2]), rhf_iterations=int(hf[3]),
                **casscf_convergence(text, roots))


def casscf_convergence(text, roots):
    """Check a CASSCF solution including projected starts without a new RHF step."""
    require('Second-order optimization converged.' in text, 'missing CASSCF convergence')
    before, after = text.split('Second-order optimization converged.')
    rows = re.findall(r'^\s*(\d+) +(\d+) +(-\d+\.\d+) +(\S+)', before, re.M)[-roots:]
    final = re.findall(r'^\s*\d+ +(\d+) +\* +\S+ +(\S+)', after, re.M)[-roots:]
    require([int(r[1]) for r in rows] == list(range(roots)) == [int(r[0]) for r in final],
            'CASSCF root labels')
    require(max(float(r[3]) for r in rows) <= 1.e-10 and
            max(float(r[1]) for r in final) <= 1.e-11, 'orbital or CI residual')
    return dict(macro=int(rows[0][0]), orbital_residual=max(float(r[3]) for r in rows),
                fci_residuals=[float(r[1]) for r in final])


def xms(text, roots, *, sssr=True, process_log=None):
    contraction = 'SS-SR' if sssr else 'MS-MR'
    # The code generation banner is printed once, even with repeated solves.
    require(all(x in text for x in ('XMS-CASPT2 rotation matrix', contraction + ' internal contraction'))
            and 'AUTO_CODEGEN_V2 active: CASPT2_sourceq' in (text if process_log is None else process_log)
            and 'freezing ' not in text, 'incorrect XMS settings')
    lines = re.findall(r'^CASPT2_ENERGY_FULLPREC state=(\d+) E=(\S+)', text, re.M)
    info = re.findall(r'^CASPT2_STATE state=(\d+) iters=(\d+) residual=(\S+) converged=(\d+) gpu_steps=(\d+)',
                      text, re.M)
    require([int(r[0]) for r in lines] == list(range(roots)) == [int(r[0]) for r in info],
            'XMS state labels')
    require(all(0 < int(n) <= 200 and 0 <= float(e) < 1.e-10 and ok == '1' and gpu == '0'
                for _, n, e, ok, gpu in info), 'XMS failed to converge')
    e = np.array([float(r[1]) for r in lines])
    require(np.isfinite(e).all() and min(np.diff(e)) > 0., 'invalid XMS spectrum')
    return e, dict(iterations=[int(r[1]) for r in info], residuals=[float(r[2]) for r in info])


@lru_cache
def singlets(a, pairs=None, tol=1.e-9):
    occ = (a//2, a//2) if pairs is None else (pairs, pairs)
    n = fci.cistring.num_strings(a, occ[0])**2
    s2 = np.column_stack([fci.spin_op.contract_ss(x, a, occ).ravel() for x in np.eye(n)])
    e, v = np.linalg.eigh(s2)
    return v[:, abs(e) < tol]


def error(e1, e2):
    # The range of the differences bounds every pairwise gap deviation.
    d = np.subtract(e1, e2)
    return float(max(max(abs(d)), np.ptp(d)))


def cas_spectrum(folder, cas, *, pairs=None, expected_mos=None, spin_tol=1.e-9):
    """Rebuild a singlet CAS from the real MO export, with explicit occupancy off half filling."""
    n, p, a, enuc, elapsed, *energies = field(read_log(folder, 'export'), 'MO_EXPORT')
    n, p, a, enuc = int(n), int(p), int(a), float(enuc)
    roots = cas['nstate']
    require((p, a, len(energies)) == (cas['nclosed'], cas['nact'], roots), 'wrong archive')
    require(expected_mos is None or n == expected_mos, 'unexpected MO count')
    if pairs is None:
        pairs = a//2
    require(0 <= pairs <= a, 'invalid active electron count')
    archived = np.array(energies, dtype=float)
    raw = np.fromfile(folder/'mo.bin', dtype=np.float64)
    h = raw[:n*n].reshape(n, n, order='F')
    g = raw[n*n:].reshape((n,)*4, order='F')
    require(np.isfinite(raw).all(), 'nonfinite integrals')
    norms = []
    for x, y in [(h, h.T), (g, g.swapaxes(0, 1)), (g, g.swapaxes(2, 3)),
                 (g, g.transpose(2, 3, 0, 1))]:
        norms.append(float(np.linalg.norm(x-y)))
        require(norms[-1] < 1.e-12*max(1., np.linalg.norm(x)), 'broken integral symmetry')
    h = .5*(h+h.T)
    for trans in [(1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)]:
        g = .5*(g+g.transpose(trans))
    f = h+2*np.einsum('pqii->pq', g[:, :, :p, :p])-np.einsum('piiq->pq', g[:, :p, :p, :])
    core = enuc+np.trace((h+f)[:p, :p])
    occ = pairs, pairs
    active = slice(p, p+a)
    u = singlets(a, pairs, spin_tol)
    require(0 < roots <= u.shape[1], 'not enough CAS singlets')
    idx, ham = fci.direct_spin1.pspace(f[active, active], g[active, active, active, active], a, occ, np=len(u))
    require(np.array_equal(idx, np.arange(len(u))), 'incomplete CAS')
    e, z = np.linalg.eigh(u.T @ ham @ u)
    e += core
    deviation = error(archived, e[:roots])
    require(deviation <= 1.e-9, f'CAS reconstruction mismatch {deviation}')
    return (dict(h=h, eri=g, enuc=enuc, nclosed=p, nact=a, nelec=occ, ci=u @ z[:, :roots]),
            archived, dict(mos=n, max_integral_symmetry_error_Eh=max(norms),
                           max_cas_spectrum_error_Eh=deviation, transform_s=float(elapsed),
                           next_singlet_gap_Eh=e[roots]-e[roots-1] if roots < len(e) else None), e)


def reconstruct(folder, cas):
    """Half-filled SA2 and SA3 archive interface used by the intersection scans."""
    return cas_spectrum(folder, cas)[:3]


def overlaps(folder, center, data):
    """One spin string has the common closed shell followed by an active occupation."""
    n, p, a = len(data['h']), data['nclosed'], data['nact']
    s = np.fromfile(folder/'cross.bin').reshape(n, n, order='F')
    closed, active = slice(p), slice(p, p+a)
    cc = s[closed, closed]
    t = s[active, active]-s[active, closed] @ np.linalg.solve(cc, s[closed, active])
    idx = fci.cistring.gen_occslst(range(a), data['nelec'][0])
    b = np.linalg.det(cc)*np.linalg.det(t[idx[:, None, :, None], idx[None, :, None, :]])
    transformed = b @ data['ci'].T.reshape(-1, len(idx), len(idx)) @ b.T
    overlap = center.T @ transformed.reshape(len(transformed), -1).T
    sv = np.linalg.svd(overlap, compute_uv=False)
    require(min(sv) > .95 and max(sv) <= 1.+1.e-8, 'model subspace lost')
    return dict(absolute=np.abs(overlap).tolist(), singular_values=sv.tolist())


def measure(folder, center):
    job = json.loads((folder/'reference.json').read_text())
    cas = job['bagel'][2]
    m = cas['nstate']
    stats = convergence(read_log(folder, 'reference'), m)
    data, archived, checks = reconstruct(folder, cas)
    log = read_log(folder, 'xms')
    energies, diagnostics = xms(log, m)
    duration, ground, count = field(log, 'XMS_TIME')
    require(abs(float(ground)-energies[0]) < 1.e-10 and int(count) == m, 'XMS probe disagreement')
    diagnostics['seconds'] = float(duration)
    if center is None:
        direct = read_log(folder, 'integrated')
        convergence(direct, m)
        integrated, _ = xms(direct, m)
        checks['integrated_vs_archive_xms_error_Eh'] = error(integrated, energies)
        require(checks['integrated_vs_archive_xms_error_Eh'] <= 1.e-9, 'XMS workflow mismatch')
    else:
        checks['casscf_vs_center'] = overlaps(folder, center, data)
    rows = dict(casscf=archived, xms=energies)
    stats['xms'] = diagnostics
    for name, method, params in [('balanced', accelerated.solve, dict(order='balanced', eta=1.e-6)),
                                 ('full', dyall.solve, dict(contraction='full'))]:
        result = method(**data, device='cpu', s=100., **params)
        require(np.linalg.norm(result['h0']-np.diag(archived)) < 1.e-9, 'wrong PT reference')
        rows[name] = result['energies']
        fallback = {k: v['fallback'] for k, v in result.get('profile', {}).items() if 'fallback' in v}
        if fallback:
            qr = krylov.solve(**data, **params)
            checks['balanced_vs_qr_Eh'] = error(result['energies'], qr['energies'])
            require(checks['balanced_vs_qr_Eh'] <= 1.e-9, 'moment fallback disagreement')
        stats[name] = dict(seconds=result['seconds'], residual_Eh=result['residual'],
                           damped_fraction=result['damped_fraction'],
                           fallback=fallback)
    gap = {k: float(e[1]-e[0]) for k, e in rows.items()}
    print(folder.name, 'gaps mEh', {k: v*1000 for k, v in gap.items()}, flush=True)
    return dict(input=job, checks=checks, diagnostics=stats,
                energies_Eh={k: v.tolist() for k, v in rows.items()}, gaps_Eh=gap), data['ci']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--generate', action='store_true')
    parser.add_argument('--case', choices=CASES, required=True)
    args = parser.parse_args()
    base = args.out.resolve(strict=True)
    if args.generate:
        if args.build is None:
            parser.error('--generate requires --build')
        generate(args.build.resolve(strict=True), base, args.case)
    else:
        points, center = {}, None
        for name, step in STEPS.items():
            row, ci = measure(base/f'{args.case}-{name}', center)
            if name == 'center':
                center = ci
            points[name] = dict(step=step, **row)
        save(base/f'{args.case}_grid.json', dict(case=args.case, numpy=np.__version__,
             pyscf=pyscf.__version__, xms=smith(), s=100., eta=1.e-6, order='balanced', points=points))
