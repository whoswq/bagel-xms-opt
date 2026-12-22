"""Solve all-electron singlet FCI twice per point and evaluate finite-s Dyall models."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import math

from prepare import MAIN, PROJECTOR_CUTOFF, THIRD_GAP_EH, np, fci, plan, require, save, xms_job, SHIFTS
import dyall
import accelerated
from scalar import krylov

SEED = 61743
OPTIONS = {
    'balanced': ('balanced', 100.0),
    'full': (None, 100.0),
    'extended': ('extended', 100.0),
    's25': ('balanced', 25.0),
    's400': ('balanced', 400.0),
}


def solve_ci(data, trial):
    """Two starts in the whole Ms=0 orbital space. No spatial symmetry labels."""
    h, g, en = data['h'], data['eri'], float(data['enuc'])
    n = len(h)
    occ = tuple(int(x) for x in data['nelec'] + data['nclosed'])
    m = math.comb(n, occ[0])
    solver = fci.direct_spin0.FCISolver()
    solver.verbose = 0
    solver.conv_tol_residual = 1.0e-10
    guess = None
    if trial in ('random', 'filtered'):
        rng = np.random.default_rng(SEED)
        guess = []
        if trial == 'filtered':
            diag = solver.make_hdiag(h, g, n, occ).reshape(m, m)
        for _ in range(3):
            c = rng.normal(size=(m, m))
            c += c.T
            if trial == 'filtered':
                # Damp high-energy determinants without choosing a spatial irrep.
                c *= np.exp(-2.0 * (diag - diag.min()))
            guess.append(c / np.linalg.norm(c))
    e, vectors = solver.kernel(
        h,
        g,
        n,
        occ,
        ci0=guess,
        nroots=3,
        tol=1.0e-13,
        ecore=en,
        lindep=1.0e-24,
        max_cycle=250,
        max_space=64,
        pspace_size=0,
    )
    op = fci.direct_spin1.absorb_h1e(h, g, n, occ, 0.5)
    residuals = [
        float(np.linalg.norm(fci.direct_spin1.contract_2e(op, x, n, occ) - (w - en) * x))
        for w, x in zip(e, vectors)
    ]
    spins = [float(fci.spin_op.spin_square0(x, n, occ)[0]) for x in vectors]
    c = np.column_stack([x.ravel() for x in vectors])
    ortho = float(np.linalg.norm(c.T @ c - np.eye(3)))
    report = dict(
        energies_Eh=e.tolist(),
        residual_norms_Eh=residuals,
        spin_squared=spins,
        orthogonality_norm=ortho,
        determinants=m * m,
        converged=np.asarray(solver.converged).tolist(),
    )
    return report, vectors


def compare_ci(data, out):
    a, va = solve_ci(data, 'diagonal')
    b, vb = solve_ci(data, 'random')
    out['fci_runs'] = dict(diagonal=a, random=b)
    if (
        not all(b['converged'])
        or max(map(abs, b['spin_squared'])) >= 1.0e-9
        or np.max(np.abs(np.subtract(a['energies_Eh'], b['energies_Eh']))) > 1.0e-9
    ):
        b, vb = solve_ci(data, 'filtered')
        out['fci_runs']['filtered'] = b
    for trial in [a, b]:
        require(
            all(trial['converged'])
            and max(trial['residual_norms_Eh']) < 1.0e-9
            and max(map(abs, trial['spin_squared'])) < 1.0e-9
            and trial['orthogonality_norm'] < 1.0e-9,
            'FCI spin, residual or normalization',
        )
    e = np.array(b['energies_Eh'])
    diff = np.subtract(a['energies_Eh'], e)
    err = float(max(np.max(np.abs(diff)), np.ptp(diff)))
    out['fci_spectrum_check_Eh'] = err
    require(err <= 1.0e-9, 'FCI roots from starts disagree')
    require(np.min(np.diff(e)) > -1.0e-10, 'FCI order')
    ov = np.array([[np.vdot(x, y) for x in va[:2]] for y in vb[:2]])
    out['fci_pair_check_singular'] = np.linalg.svd(ov, compute_uv=False).tolist()
    # In the full CI string order, occupy each inactive spatial MO once per spin.
    # Any common fermionic phase convention cancels from squared singular values.
    p, m = int(data['nclosed']), int(data['nact'])
    n, na = len(data['h']), int(data['nelec'][0])
    strings = fci.cistring.make_strings(range(m), na)
    addr = fci.cistring.strs2addr(n, p + na, (strings << p) | ((1 << p) - 1))
    ci = data['ci']
    link = np.vstack([v[np.ix_(addr, addr)].ravel() @ ci for v in vb])
    weights = np.linalg.svd(link[:2], compute_uv=False) ** 2
    out['model_check'] = dict(
        squared_cas_overlaps=(link**2).tolist(),
        principal_weights=weights.tolist(),
        third_gap_Eh=float(e[2] - e[1]),
        status='matched'
        if (weights[-1] >= PROJECTOR_CUTOFF and e[2] - e[1] >= THIRD_GAP_EH)
        else 'flagged',
    )
    if out['model_check']['status'] == 'matched':
        require(min(out['fci_pair_check_singular']) > 1.0 - 1.0e-8, 'FCI pair disagreement')
    out['fci'] = dict(energies_Eh=e[:2].tolist())


def run_model(data, order, s):
    if order is None:
        r = dyall.solve(**data, contraction='full', s=s, inspect_resonance=True)
    else:
        r = accelerated.solve(**data, order=order, s=s, eta=1.0e-6)
    result = dict(
        energies_Eh=r['energies'].tolist(),
        abs_h01_Eh=float(abs(r['heff'][0, 1])),
        residual_Eh=float(r['residual']),
        amplitude_norm=float(r['amplitude_norm']),
        damped_fraction=float(r['damped_fraction']),
    )
    if order is None:
        result['resonance_norm_Eh'] = float(r['resonance']['norm'])
    if order == 'balanced' and s == 100.0:
        other = krylov.solve(**data, order=order, s=s, eta=1.0e-6, backend='qr')
        diff = other['energies'] - r['energies']
        err = float(max(np.max(np.abs(diff)), np.ptp(diff)))
        delta = float(np.linalg.norm(other['heff'] - r['heff']))
        result['qr_max_spectrum_error_Eh'] = err
        result['qr_matrix_error_Eh'] = delta
        result['qr_matrix_limit_Eh'] = 1.0e-12 * max(
            1.0, float(np.linalg.norm(other['heff'])), float(np.linalg.norm(r['heff']))
        )
        require(err <= 1.0e-9 and delta <= result['qr_matrix_limit_Eh'], 'independent QR check')
    return result


def solve(folder):
    out = json.loads((folder / 'metadata.json').read_text())
    if 'reference' in out['failures']:
        return out
    with np.load(folder / 'input.npz') as z:
        data = dict(z)
    try:
        compare_ci(data, out)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        out['failures']['fci'] = str(exc)
    for name, (order, s) in OPTIONS.items():
        try:
            out[name] = run_model(data, order, s)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            out['failures'][name] = str(exc)
    print(out['key'], out['failures'] or out['model_check']['status'], flush=True)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        points = list(pool.map(solve, [args.cases / key for key, _, _ in plan()]))
    record = dict(
        build=json.loads((args.cases / 'build.json').read_text()),
        main_species=MAIN,
        projector_cutoff=PROJECTOR_CUTOFF,
        third_gap_Eh=THIRD_GAP_EH,
        smith_inputs={key: xms_job(shift) for key, shift in SHIFTS.items()},
        dyall=dict(order_and_s=OPTIONS, eta=1.0e-6),
        random_seed=SEED,
        points=points,
    )
    save(args.output, record)
