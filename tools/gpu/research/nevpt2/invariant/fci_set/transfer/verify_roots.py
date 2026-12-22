"""Resolve missing third singlets using a separate unreduced Ms=0 Lanczos solve."""
import argparse
import json
from math import comb
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as prep
import solve
from prepare import fci, np, require, save
from scipy.sparse.linalg import LinearOperator, eigsh

SEED = 18198


def lanczos(data):
    h, g = data['h'], data['eri']
    n = len(h)
    occ = tuple(int(x) + int(data['nclosed']) for x in data['nelec'])
    require(occ[0] == occ[1], 'expected Ms=0')
    m = comb(n, occ[0])
    eff = fci.direct_spin1.absorb_h1e(h, g, n, occ, .5)
    index = fci.cistring.gen_linkstr_index(range(n), occ[0], tril=True)

    def apply(v):
        return fci.direct_spin1.contract_2e(eff, v.reshape(m, m), n, occ, (index, index)).ravel()

    op = LinearOperator((m*m, m*m), matvec=apply, dtype=float)
    v0 = np.random.default_rng(SEED).normal(size=m*m)
    energies, vectors = eigsh(op, k=12, tol=1.e-13, which='SA', v0=v0, ncv=60)
    s2 = np.array([fci.spin_op.spin_square0(x.reshape(m, m), n, occ)[0] for x in vectors.T])
    singles = np.flatnonzero(abs(s2) < 1.e-9)[:3]
    require(len(singles) == 3, 'not enough low singlets')
    err = np.array([np.linalg.norm(apply(v) - e*v) for v, e in zip(vectors.T, energies)])
    require(np.max(err) < 1.e-9 and np.linalg.norm(vectors.T @ vectors - np.eye(12)) < 1.e-9,
            'Lanczos residual or normalization')
    energies += data['enuc']
    result = dict(energies_Eh=energies.tolist(), spin_squared=s2.tolist(),
                  residual_norms_Eh=err.tolist(), singlets=singles.tolist())
    return result, energies[singles], vectors[:, singles]


def check_point(folder, row):
    with np.load(folder / 'input.npz') as z:
        data = dict(z)
    report, e, vec = lanczos(data)
    row['lanczos'] = report
    trial = 'filtered' if 'filtered' in row['fci_runs'] else 'random'
    # The combination of a filtered Davidson start and an unconstrained Lanczos
    # test may recover a skipped third singlet if *both* lowest roots agree.
    run, guess = solve.solve_ci(data, trial)
    for start, count in [('diagonal', 2), (trial, 3)]:
        before = row['fci_runs'][start]
        require(all(before['converged']) and max(before['residual_norms_Eh']) < 1.e-9
                and max(map(abs, before['spin_squared'])) < 1.e-9
                and before['orthogonality_norm'] < 1.e-9, 'invalid Davidson root')
        diff = np.subtract(before['energies_Eh'], e)
        report[start + '_minus_lanczos_Eh'] = diff.tolist()
        require(max(np.max(abs(diff[:count])), np.ptp(diff[:count])) <= 1.e-9,
                'Davidson roots inconsistent with Lanczos')
    trial_diff = np.subtract(run['energies_Eh'], e)
    require(all(run['converged']) and max(np.max(abs(trial_diff)), np.ptp(trial_diff)) <= 1.e-9
            and max(run['residual_norms_Eh']) < 1.e-9, 'Davidson repeat failed')
    pair = np.column_stack([g.ravel() for g in guess[:2]])
    overlap = np.linalg.svd(pair.T @ vec[:, :2], compute_uv=False)
    report['davidson_pair_singular'] = overlap.tolist()
    require(overlap.min() > 1 - 1.e-8, 'FCI subspaces disagree')
    p, a, na = map(int, (data['nclosed'], data['nact'], data['nelec'][0]))
    n = len(data['h'])
    m = comb(n, na + p)
    strings = fci.cistring.make_strings(range(a), na)
    addr = fci.cistring.strs2addr(n, p + na, (strings << p) | ((1 << p) - 1))
    sub = vec[(addr[:, None] * m + addr[None, :]).ravel()]
    link = sub.T @ data['ci']
    w = np.linalg.svd(link[:2], compute_uv=False)**2
    gap = e[2] - e[1]
    status = 'matched' if (w.min() >= prep.PROJECTOR_CUTOFF and gap >= prep.THIRD_GAP_EH) else 'flagged'
    report['principal_weights'] = w.tolist()
    if 'fci' in row['failures']:
        require(row['failures']['fci'] == 'FCI roots from starts disagree', 'unresolved FCI failure')
        row['initial_fci_failure'] = row['failures'].pop('fci')
        row['model_check'] = dict(squared_cas_overlaps=(link**2).tolist(),
                                  principal_weights=w.tolist(), third_gap_Eh=float(gap), status=status)
        row['fci'] = dict(energies_Eh=run['energies_Eh'][:2])
    else:
        require(row['model_check']['status'] == status and
                np.max(np.abs(np.subtract(row['model_check']['principal_weights'], w))) < 1.e-8,
                'different model-space classification')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    record = json.loads((args.run / 'raw.json').read_text())
    record['lanczos_seed'] = SEED
    for row in record['points']:
        if 'reference' not in row['failures']:
            check_point(args.run / 'cases' / row['key'], row)
            print(row['key'], row['model_check']['status'], row.get('initial_fci_failure', ''), flush=True)
    save(args.output, record)
