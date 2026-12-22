"""Small-space CPU comparison on a single BAGEL SA-CASSCF reference per molecule."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

import numpy as np

CASES = ('lih', 'water', 'h2co')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def reference(case):
    if case == 'lih':
        xyz = [('Li', 0., 0., 0.), ('H', 0., 0., 1.60)]
        aux, closed, active = 'svp-jkfit', 1, 2
    elif case == 'water':
        xyz = [('O', 0., 0., 0.), ('H', 0., -.757, .587), ('H', 0., .757, .587)]
        aux, closed, active = 'cc-pvdz-jkfit', 3, 4
    elif case in ('h2co', 'h2co8', 'h2co10'):
        xyz = [('O', 0., 0., 1.210), ('C', 0., 0., 0.),
               ('H', 0., .936, -.584), ('H', 0., -.936, -.584)]
        aux = 'cc-pvdz-jkfit'
        active = {'h2co': 6, 'h2co8': 8, 'h2co10': 10}[case]
        closed = (16 - active)//2
    else:
        raise ValueError(case)
    molecule = dict(title='molecule', basis='cc-pvdz', df_basis=aux, angstrom=True,
                    geometry=[dict(atom=a, xyz=r) for a, *r in xyz])
    hf = dict(title='hf', thresh=1.e-11, maxiter=200, compensated_df=True, report_scf=True)
    cas = dict(title='casscf', nclosed=closed, nact=active, nstate=2, nspin=0, charge=0,
               thresh=1.e-10, thresh_fci=1.e-11, maxiter=200, maxiter_fci=100)
    if case == 'water':
        # The contiguous frontier guess misses the convergence target.
        cas.update(active=[3, 5, 6, 7])
    return dict(bagel=[molecule, hf, cas, dict(title='save_ref', file='ref')])


def smith():
    opt = dict(enabled=True, auto_codegen=2, caspt2_iter_profile=True)
    return dict(smith=dict(title='smith', method='caspt2', ms=True, xms=True, sssr=True,
                           shift=.2, shift_imag=True, frozen=False, thresh=1.e-10,
                           maxtile=24, maxiter=200, smith_opt=opt))


def save(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write('\n')


def run(folder, label, *cmd):
    path = folder / (label + '.log')
    with path.open('xb') as stream:
        status = subprocess.run(cmd, cwd=folder, stdout=stream, stderr=subprocess.STDOUT)
    text = path.read_text(errors='replace')
    require(not status.returncode and 'EXCEPTION' not in text and 'Convergence not reached' not in text,
            f'process or convergence failure in {path}')
    return text


def field(text, prefix):
    rows = [line.split()[1:] for line in text.splitlines() if line.startswith(prefix + ' ')]
    require(len(rows) == 1, f'expected one {prefix}')
    return rows[0]


def parse_reference(text, case):
    cas = reference(case)['bagel'][2]
    electrons = re.search(r'Number of electrons\s*:\s*(\d+)', text)
    require(electrons and int(electrons[1]) == 2*cas['nclosed'] + cas['nact'],
            'expected a half-filled active space')
    require('SCF iteration converged.' in text and 'Second-order optimization converged.' in text,
            'incomplete SA-CASSCF reference')
    rhf = re.search(r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)', text)
    require(rhf and float(rhf[2]) < 1.e-11, 'RHF convergence failure')
    fci_rows = re.findall(r'^\s*\d+ +([01]) +\* +\S+ +(\S+)', text, re.M)[-2:]
    require([i for i, _ in fci_rows] == ['0', '1'] and
            all(0 <= float(r) <= 1.e-11 for _, r in fci_rows), 'final FCI convergence failure')
    return dict(rhf_Eh=float(rhf[1]), rhf_residual=float(rhf[2]), rhf_iterations=int(rhf[3]),
                fci_final_residuals=[float(r) for _, r in fci_rows])


def export(folder, text, case):
    """Recover singlet CI vectors in PySCF order and verify the archive energies."""
    from pyscf import fci
    n, p, a, nuc, _, e0, e1 = field(text, 'MO_EXPORT')
    n, p, a, nuc = int(n), int(p), int(a), float(nuc)
    cas = reference(case)['bagel'][2]
    require((p, a) == (cas['nclosed'], cas['nact']), 'wrong active space')
    # All benchmark spaces are half filled.
    occ = (a//2, a//2)
    data = np.fromfile(folder / 'mo.bin', dtype=np.float64)
    h = data[:n*n].reshape((n, n), order='F')
    eri = data[n*n:].reshape((n,)*4, order='F')
    require(np.isfinite(data).all(), 'non-finite MO integrals')
    errors = []
    for x, y in [(h, h.T), (eri, eri.swapaxes(0, 1)), (eri, eri.swapaxes(2, 3)),
                 (eri, eri.transpose(2, 3, 0, 1))]:
        errors.append(float(np.linalg.norm(x-y)))
        require(errors[-1] <= 1.e-12*max(1., np.linalg.norm(x)), 'invalid real MO integral symmetries')
    h = .5*(h+h.T)
    for axes in [(1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)]:
        eri = .5*(eri + eri.transpose(axes))
    sl = slice(p, p+a)
    f = h + 2*np.einsum('pqii->pq', eri[:, :, :p, :p]) - np.einsum('piiq->pq', eri[:, :p, :p, :])
    ecore = nuc + np.trace((h + f)[:p, :p])
    solver = fci.direct_spin0.FCISolver()
    if a >= 8:
        solver.conv_tol_residual = 1.e-10
        solver.lindep = 1.e-22
        solver.max_space = 50
    energies, roots = solver.kernel(f[sl, sl], eri[sl, sl, sl, sl], a, occ, ecore=ecore,
                                    nroots=2, tol=1.e-14, max_cycle=100)
    archived = np.array([float(e0), float(e1)])
    diff = float(np.max(np.abs(energies - archived)))
    gap_diff = float(abs(np.diff(energies)[0] - np.diff(archived)[0]))
    require(np.all(solver.converged) and max(diff, gap_diff) < 1.e-9, f'CAS energy mismatch {diff}')
    ci = np.column_stack([v.ravel() for v in roots])
    np.savez(folder / 'input.npz', h=h, eri=eri, enuc=nuc, nclosed=p, nact=a, nelec=occ,
             cas_energies=archived, ci=ci)
    return dict(nmo=n, nclosed=p, nact=a, nelec=occ, enuc=nuc, cas_Eh=archived.tolist(),
                cas_check_max_abs_Eh=diff, cas_gap_check_abs_Eh=gap_diff,
                integral_symmetry_max_frobenius_Eh=max(errors))


def parse_smith(text):
    require('XMS-CASPT2 rotation matrix' in text and 'SS-SR internal contraction' in text,
            'wrong XMS-CASPT2 mode')
    require('AUTO_CODEGEN_V2 active: CASPT2_sourceq' in text and 'freezing ' not in text
            and 'using 1 threads per process' in text, 'unexpected solver path')
    roots = re.findall(r'^CASPT2_ENERGY_FULLPREC state=(\d+) E=(\S+)', text, re.M)
    info = re.findall(r'CASPT2_STATE state=(\d+) iters=(\d+) residual=(\S+) converged=(\d+) gpu_steps=(\d+)', text)
    require([int(row[0]) for row in roots] == [0, 1] == [int(row[0]) for row in info],
            'wrong state count')
    energies = [float(row[1]) for row in roots]
    for _, iters, residual, ok, steps in info:
        require(ok == '1' and steps == '0' and 0 < int(iters) <= 200 and 0 <= float(residual) < 1.e-10,
                'invalid CPU CASPT2 convergence diagnostics')
    seconds, e0, h01 = map(float, field(text, 'XMS_TIME'))
    require(0 < seconds < np.inf and np.isfinite(energies).all() and abs(e0-energies[0]) < 1.e-10,
            'inconsistent timing or root energy')
    return dict(energies_Eh=energies, seconds=seconds, abs_h01_Eh=abs(h01), iterations=[int(r[1]) for r in info],
                residuals=[float(r[2]) for r in info])


def evaluate(path, check_phase):
    """One fresh Python interpreter per sample, timer lives inside solve()."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import dyall

    with np.load(path, allow_pickle=False) as arrays:
        inputs = dict(arrays)
    archived = inputs.pop('cas_energies')
    result = dyall.solve(**inputs, s=100., device='cpu')
    require(np.allclose(np.linalg.eigvalsh(result['h0']), archived, atol=1.e-9, rtol=0),
            'Dyall model energies do not match the reference')
    report = dict(energies_Eh=result['energies'].tolist(), seconds=result['seconds'],
                  abs_h01_Eh=float(abs(result['heff'][0, 1])),
                  model_residual=float(result['residual']), s=result['s'])
    if check_phase:
        # Independent root phases are arbitrary. Flip one and transform back.
        phase = np.diag([1., -1.])
        inputs['ci'] = inputs['ci'] @ phase
        test = dyall.solve(**inputs, s=100., device='cpu')
        err = np.linalg.norm(phase @ test['heff'] @ phase - result['heff'])
        require(err <= 1.e-12, 'CI phase covariance failure')
        report['phase_check_frobenius_Eh'] = float(err)
    print(json.dumps(report, allow_nan=False))


def trials(args, case):
    folder = args.out / case
    folder.mkdir()
    save(folder / 'reference.json', reference(case))
    save(folder / 'smith.json', smith())
    text = run(folder, 'reference', args.bagel, 'reference.json')
    meta = parse_reference(text, case)
    rows = []
    for rep in range(args.repeat):
        xms = parse_smith(run(folder, f'xms.{rep}', args.probe, 'ref', 'smith.json'))
        mo = run(folder, f'mo.{rep}', args.probe, 'ref', 'export')
        if not rep:
            meta.update(export(folder, mo, case))
        transform = float(field(mo, 'MO_EXPORT')[4])
        option = '--evaluate' if rep else '--evaluate-phase'
        dyall = json.loads(run(folder, f'dyall.{rep}', sys.executable, '-B',
                               Path(__file__).resolve(), option, 'input.npz'))
        require(min(transform, dyall['seconds']) > 0, 'invalid timing')
        for method in (xms, dyall):
            method['gap_Eh'] = method['energies_Eh'][1] - method['energies_Eh'][0]
        rows.append(dict(xms=xms, dyall=dyall, transform_s=transform, dyall_total_s=transform+dyall['seconds']))
    for method in ('xms', 'dyall'):
        energies = np.array([r[method]['energies_Eh'] for r in rows])
        gaps = np.array([r[method]['gap_Eh'] for r in rows])
        require(energies.shape == (args.repeat, 2) and gaps.min() > 0 and
                max(np.ptp(energies, axis=0).max(), np.ptp(gaps)) <= 1.e-9, 'unstable repeats')
    times = dict(xms=median(r['xms']['seconds'] for r in rows),
                 dyall_solver=median(r['dyall']['seconds'] for r in rows),
                 dyall_transform=median(r['transform_s'] for r in rows),
                 dyall_with_transform=median(r['dyall_total_s'] for r in rows))
    summary = dict(case=case, reference=meta, median_s=times,
                   dyall_over_xms=times['dyall_with_transform']/times['xms'], samples=rows)
    save(folder / 'results.json', summary)
    print(case, json.dumps(times), 'ratio', summary['dyall_over_xms'])
    # Keep the bundled report small. Per-repeat diagnostics remain in results.json.
    summary.pop('samples')
    for method in ('xms', 'dyall'):
        info = dict(rows[0][method])
        info.pop('seconds')
        info['seconds'] = [r[method]['seconds'] for r in rows]
        summary[method] = info
    summary['transform_s'] = [r['transform_s'] for r in rows]
    return summary


def main():
    import pyscf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bagel', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=7)
    args = parser.parse_args()
    require(args.repeat > 0, 'positive repeat count required')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BAGEL_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    args.bagel = args.bagel.resolve(strict=True)
    args.probe = args.probe.resolve(strict=True)
    args.out.mkdir(parents=True)
    meta = dict(pyscf=pyscf.__version__, numpy=np.__version__, python=sys.version.split()[0],
                cpu_threads=1, affinity=sorted(os.sched_getaffinity(0)), repeat=args.repeat,
                reference={case: reference(case) for case in CASES}, smith=smith())
    save(args.out / 'metadata.json', meta)
    results = [trials(args, case) for case in CASES]
    save(args.out / 'benchmark.json', dict(metadata=meta, results=results))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] in ('--evaluate', '--evaluate-phase'):
        evaluate(Path(sys.argv[2]), sys.argv[1] == '--evaluate-phase')
    else:
        main()
