"""Build equal-weight BAGEL references for a fixed series of small molecules.

Every listed point is attempted once. Failed attempts are part of the record.
"""
import argparse
import math
import os
from pathlib import Path
import re
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'xms/current'), str(ROOT / 'xms'), str(ROOT)]
from experiment import build_info, execute, B2A
from benchmark import reference, save, smith, field, parse_smith, require
import numpy as np
from pyscf import fci

os.environ['BAGEL_SHARE'] = str(ROOT.parents[4] / 'src/basis')
CASES = {
    'LiH': [1.2, 1.6, 2.0, 2.5, 3.2],
    'H4': [0.75, 0.90, 1.05, 1.20, 1.35],
    'BeH2': [1.10, 1.25, 1.40, 1.55, 1.70],
    'H6': [0.75, 0.90, 1.05, 1.20, 1.35],
    'H2O': [0.85, 0.96, 1.10, 1.30, 1.55],
    'CH2': [0.95, 1.10, 1.25, 1.40, 1.55],
    'NH3': [0.90, 1.00, 1.10, 1.20, 1.35],
}
MAIN = ('LiH', 'H4', 'BeH2', 'H6')
# Only these two reference diagnostics partition the completed set.
PROJECTOR_CUTOFF = 0.5
THIRD_GAP_EH = 1.0e-5
SHIFTS = {'xms': 0.2, 'xms01': 0.1, 'xms03': 0.3}


def plan():
    for species, lengths in CASES.items():
        for i, r in enumerate(lengths, 1):
            yield f'{species}-{i}', species, r


def input_job(species, r, case='primary', diagnostics=None):
    """Use a fixed selection rule per scan, defaulting to contiguous frontier orbitals."""
    job = reference('lih')
    mol, _, cas, _ = job['bagel']
    mol['basis'] = 'cc-pvdz' if species in ('LiH', 'H4') else ('6-31g' if species in MAIN else 'sto-3g')
    mol['df_basis'] = 'svp-jkfit' if species in ('LiH', 'BeH2') else 'cc-pvdz-jkfit'
    if species == 'LiH':
        coords = [('Li', 0.0, 0.0, 0.0), ('H', 0.0, 0.0, r)]
        p, a = 1, 2
    elif species in ('H4', 'H6'):
        # Small transverse offsets break inversion. Every other axial step varies.
        n = int(species[1])
        coords = [
            ('H', x, 0.0, (i // 2) * (0.80 + r) + (i % 2) * 0.80)
            for i, x in enumerate([0.0, 0.0, 0.10, -0.05, -0.08, 0.12][:n])
        ]
        p, a = 1, n - 2
    elif species in ('BeH2', 'H2O', 'CH2'):
        elem, theta, p, a = {
            'BeH2': ('Be', 130.0, 1, 4),
            'H2O': ('O', 104.5, 4, 2),
            'CH2': ('C', 102.0, 2, 4),
        }[species]
        t = math.radians(theta)
        coords = [
            (elem, 0.0, 0.0, 0.0),
            ('H', 0.0, 0.0, r),
            ('H', 0.0, 1.04 * r * math.sin(t), 1.04 * r * math.cos(t)),
        ]
    elif species == 'NH3':
        coords = [('N', 0.0, 0.0, 0.0)]
        for k, factor in enumerate([1.0, 1.04, 0.97]):
            t = k * math.pi * 2 / 3
            xy = math.sqrt(1.0 - 0.36**2)
            coords.append(
                ('H', r * factor * xy * math.cos(t), r * factor * xy * math.sin(t), 0.36 * r * factor)
            )
        p, a = 3, 4
    else:
        raise ValueError(species)
    mol['geometry'] = [dict(atom=atom, xyz=xyz) for atom, *xyz in coords]
    cas.update(nclosed=p, nact=a)
    if case == 'control':
        require(species in MAIN, 'control only for main species')
        mol['basis'] = 'sto-3g'
    elif case in ('water43', 'water44'):
        require(species == 'H2O', 'expanded space for water only')
        cas.update(nclosed=3, nact=int(case[-1]))
    elif case == 'tracked':
        require(species == 'H2O', 'track out-of-plane orbital only for water')
        orbital = px_orbital(mol)
        cas.update(active=[orbital['index'], 6])
        if diagnostics is not None:
            diagnostics['odd_orbital'] = orbital
    else:
        require(case == 'primary', 'invalid panel')
    return job


def px_orbital(mol):
    """Locate the odd RHF orbital in the molecular yz plane independently of FCI."""
    from pyscf import gto, scf

    coords = [(x['atom'], np.asarray(x['xyz']) / B2A) for x in mol['geometry']]
    m = gto.M(atom=coords, basis=mol['basis'], unit='Bohr', verbose=0)
    mf = scf.RHF(m).density_fit(auxbasis=mol['df_basis']).run(conv_tol=1.0e-13)
    require(mf.converged, 'oxygen px RHF')
    ao = m.search_ao_label('O 2px')
    require(len(ao) == 1, 'minimal out-of-plane function')
    i = int(np.argmax(abs(mf.mo_coeff[ao[0], :5])))
    require(abs(mf.mo_coeff[ao[0], i]) > 0.999, 'ambiguous out-of-plane orbital')
    return dict(
        index=i + 1,
        mo_energies_Eh=mf.mo_energy.tolist(),
        rhf_Eh=float(mf.e_tot),
        oxygen_px=mf.mo_coeff[ao[0]].tolist(),
    )


def xms_job(shift):
    job = smith()
    job['smith']['shift'] = shift
    return job


def singlet_occupancy(nact, active_e=None):
    if active_e is None:
        active_e = 4 if nact == 3 else nact
    require(0 < active_e <= 2 * nact and active_e % 2 == 0, 'invalid singlet occupation')
    return (active_e // 2,) * 2


def reference_check(log, cas, active_e=None):
    dec = r'^\s*(\d+) +([01]) +(\* +)?(-?[0-9.]+) +([0-9.eE+-]+)'
    n = re.search(r'Number of electrons\s*:\s*(\d+)', log)
    active_e = sum(singlet_occupancy(cas['nact'], active_e))
    require(n and int(n[1]) == 2 * cas['nclosed'] + active_e, 'unexpected electron count')
    rhf = re.search(r'RHF_RESULT energy=(\S+) residual=(\S+) iterations=(\d+)', log)
    require(rhf and float(rhf[2]) <= 1.0e-11 and 'SCF iteration converged.' in log, 'RHF convergence')
    opt = 'Second-order optimization converged.'
    require(opt in log, 'orbital convergence')
    left, right = log.split(opt)
    orbital = [x for x in re.findall(dec, left, re.M) if x[1] == '0'][-1]
    final = re.findall(dec, right, re.M)[-2:]
    require(float(orbital[-1]) <= 1.0e-10, 'orbital threshold')
    require(
        [x[1] for x in final] == ['0', '1']
        and all(x[2] and 0 <= float(x[-1]) <= 1.0e-11 for x in final),
        'CAS CI convergence',
    )
    return dict(
        rhf_Eh=float(rhf[1]),
        rhf_residual=float(rhf[2]),
        rhf_iterations=int(rhf[3]),
        orbital_final_index=int(orbital[0]),
        orbital_residual=float(orbital[-1]),
        ci_residuals=[float(x[-1]) for x in final],
    )


def integrals(folder, log, cas, active_e=None):
    n, p, a, en, _, e0, e1 = field(log, 'MO_EXPORT')
    n, p, a = int(n), int(p), int(a)
    require((p, a) == (cas['nclosed'], cas['nact']), 'unexpected block sizes')
    raw = np.fromfile(folder / 'mo.bin', dtype=np.float64)
    require(np.isfinite(raw).all(), 'non-finite integrals')
    h = raw[: n * n].reshape(n, n, order='F')
    g = raw[n * n :].reshape((n,) * 4, order='F')
    perms = [(1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)]
    errors = [float(np.linalg.norm(h - h.T))] + [
        float(np.linalg.norm(g - g.transpose(q))) for q in perms
    ]
    require(
        errors[0] <= 1.0e-12 * max(1.0, np.linalg.norm(h))
        and max(errors[1:]) <= 1.0e-12 * max(1.0, np.linalg.norm(g)),
        'broken integral symmetry',
    )
    h = 0.5 * (h + h.T)
    for q in perms:
        g = 0.5 * (g + g.transpose(q))
    sl = slice(p, p + a)
    f = h + 2 * np.einsum('pqii->pq', g[:, :, :p, :p]) - np.einsum('piiq->pq', g[:, :p, :p, :])
    core = float(en) + np.trace((f + h)[:p, :p])
    occ = singlet_occupancy(a, active_e)
    solver = fci.direct_spin0.FCISolver()
    energies, vectors = solver.kernel(f[sl, sl], g[sl, sl, sl, sl], a, occ, nroots=2, ecore=core)
    spins = [float(fci.spin_op.spin_square0(v, a, occ)[0]) for v in vectors]
    require(np.all(solver.converged) and np.max(np.abs(spins)) < 1.0e-10, 'CAS reconstruction')
    ci = np.column_stack([v.ravel() for v in vectors])
    errors_e = np.subtract(energies, [float(e0), float(e1)])
    require(max(np.max(np.abs(errors_e)), np.ptp(errors_e)) <= 1.0e-9, 'CAS spectrum')
    np.savez(folder / 'input.npz', h=h, eri=g, enuc=float(en), nclosed=p, nact=a, nelec=occ, ci=ci)
    return dict(
        nmo=n,
        nclosed=p,
        nact=a,
        nelec=occ,
        enuc_Eh=float(en),
        integral_symmetry_norms=errors,
        cas_reconstruction_errors_Eh=errors_e.tolist(),
        cas_spin_squared=spins,
        cas_Eh=[float(e0), float(e1)],
    )


def reason(folder, exc):
    """Record diagnostic messages without local build paths."""
    for name in ['reference', 'export', 'xms', 'xms01', 'xms03']:
        if str(exc).endswith(name + '.log'):
            txt = (folder / (name + '.log')).read_text(errors='replace')
            for token in ('Convergence not reached', 'EXCEPTION', 'did not converge', 'failed'):
                if token in txt:
                    return f'{name}: {token}'
    return str(exc).replace(str(folder), 'CASE')


def prepare(args):
    build, out, item = args
    key, species, r, *case = item
    folder = out / key
    folder.mkdir()
    details = {}
    job = input_job(species, r, *case, diagnostics=details)
    cas = job['bagel'][2]
    save(folder / 'reference.json', job)
    report = dict(key=key, species=species, length_A=r, job=job, failures={}, **details)
    try:
        log, _ = execute(folder, 'reference', build / 'BAGEL', 'reference.json')
        report['reference'] = reference_check(log, cas)
        exp, _ = execute(folder, 'export', build / 'xms_probe', 'ref', 'export')
        report['reference'].update(integrals(folder, exp, cas))
    except (ValueError, RuntimeError, IndexError) as exc:
        report['failures']['reference'] = reason(folder, exc)
    else:
        for name, shift in SHIFTS.items():
            save(folder / (name + '.json'), xms_job(shift))
            try:
                probe, _ = execute(folder, name, build / 'xms_probe', 'ref', name + '.json')
                data = parse_smith(probe)
                data.pop('seconds')
                require(data['energies_Eh'][1] > data['energies_Eh'][0], 'invalid XMS order')
                report[name] = data
            except (ValueError, RuntimeError, IndexError) as exc:
                report['failures'][name] = reason(folder, exc)
    print(key, report['failures'] or 'OK', flush=True)
    save(folder / 'metadata.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    build = args.build.resolve(strict=True)
    out = args.out.resolve()
    meta = build_info(build)
    out.mkdir()
    save(out / 'build.json', meta)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(prepare, [(build, out, c) for c in plan()]))
